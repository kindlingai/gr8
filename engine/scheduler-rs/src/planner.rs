//! The S2 batch planner (s2_batch.h `s2::Batch`, docs/HOST-CORE.md R3b): which engine steps each round runs, their
//! rows, and the acceptance and drafter state between rounds. Hooks must not call back into the planner: it holds its
//! state mutably while it waits for them. The state lives here. The C++ `s2::Batch` is a facade over it: it passes the
//! settings in as plain data, answers the hooks, and writes the round log.
//!
//! Per session the step sequence is the one rank.cuh mtp_sequence runs for that session alone. A round is one main
//! step (every active session's verify rows), one first-form draft step, and K-1 chain steps. A solo DFlash2 session
//! runs dflash_sequence's rounds instead. The drafter choice, the confidence stops, the insert rule and the n-gram
//! source decide within that, and s2_batch.h's header describes each. The functions here keep the C++'s names, order
//! of operations and floating-point expressions: every rank, and a replay of a round log, must decide the same.

use crate::dsp_spec::{CDspCfg, CDspStats, DspBatchReq, DspDrafts, DspSpecLen, DspSt, PldIndex, CAND_DFL, CAND_DSP, CAND_MTP, DSP_B, DSP_BATCH_MAX, DSP_KX};
use crate::ngram::NgramTable;
use crate::spec_len::{dmax, dmin, SpecLen, KX};
use std::time::Instant;

/// DFlash2 block rows: the bonus row and 7 drafts (dflash.cuh dfl::B)
pub const DFL_B: usize = 8;
/// the drafter's window and its KV ring, positions (dfl::WIN, dfl::RING)
pub const DFL_WIN: i32 = 2048;
pub const DFL_RING: i32 = 4096;
/// the most session slots a planner holds (g6s2::MAX_SESSIONS is 8 or 32)
pub const MAX_SLOTS: usize = 32;
/// verify rows of the drafter choice's cost table: 1..VX
pub const VX: usize = KX + 1;

pub const MAIN: i32 = 0;
pub const DRAFT: i32 = 1;
pub const CHAIN: i32 = 2;
pub const TAIL: i32 = 0;
pub const DECODE1: i32 = 1;
pub const ROUND: i32 = 2;

/// the k1 split classes of bind::k1_split: 1 row / 2-3 rows / 4+ rows
pub fn row_class(rows: i32) -> i32 {
    if rows == 1 {
        1
    } else if rows <= 3 {
        3
    } else {
        5
    }
}

/// GR8_DS_SESS_DRAFTS (s2/ds41_sess_drafts.h): the drafts a session of a shared round of n verifies
pub fn sess_drafts_kv(k: i32, max_rows: i32, n: i32) -> i32 {
    if k <= 0 || n < 1 || max_rows < 1 {
        return 0;
    }
    k.min(max_rows / n - 1).max(0)
}

/// the most sessions that still draft, at most slots
pub fn sess_drafts_max(k: i32, max_rows: i32, slots: i32) -> i32 {
    let mut n = 0;
    while n < slots && sess_drafts_kv(k, max_rows, n + 1) >= 1 {
        n += 1;
    }
    n
}

/// One row of a step (s2_batch.h Row). spos: the position the row's sample is keyed to.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Row {
    pub sess: i32,
    pub tok: i32,
    pub pos: i32,
    pub spos: i32,
    pub tgt: i32,
}

/// One drafter step (s2_batch.h DflReq).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DflReq {
    pub sess: i32,
    pub rows: i32,
    pub pos0: i32,
    pub tok0: i32,
    pub lo: i32,
    pub query: bool,
    pub phase: i32,
}

/// The drafter's answer (s2_batch.h DflDrafts).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DflDrafts {
    pub tok: [i32; DFL_B],
    pub lp: [f32; DFL_B],
}

/// One engine step as the planner builds it (s2_batch.h Step, less the driver's scheduler_decode). The planner keeps
/// one per step kind and refills it, so a round allocates nothing once the buffers have grown.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StepBuf {
    pub kind: i32,
    pub event: i32,
    pub cls: i32,
    pub round: i64,
    pub round_active: i32,
    pub sess: Vec<i32>,
    pub row0: Vec<i32>,
    pub rows: Vec<i32>,
    pub ctx: Vec<i32>,
    pub ev: Vec<i32>,
    pub r: Vec<Row>,
}

impl StepBuf {
    /// a new step: the C++ Step's defaults (event ROUND, class 1) with the given kind, round and active count
    fn begin(&mut self, kind: i32, round: i64, round_active: i32) -> &mut Self {
        self.kind = kind;
        self.event = ROUND;
        self.cls = 1;
        self.round = round;
        self.round_active = round_active;
        self.sess.clear();
        self.row0.clear();
        self.rows.clear();
        self.ctx.clear();
        self.ev.clear();
        self.r.clear();
        self
    }
    pub fn m(&self) -> i32 {
        self.r.len() as i32
    }
    /// add_rows: session q's rows (pushed after this call into r), its event class ev
    fn open(&mut self, q: i32, ev: i32) {
        self.sess.push(q);
        self.row0.push(self.m());
        self.ev.push(ev);
    }
    /// closes the session open() started: its row count and context
    fn close(&mut self) {
        let r0 = *self.row0.last().unwrap();
        self.rows.push(self.m() - r0);
        self.ctx.push(self.r.last().unwrap().pos + 1);
    }
    /// m draft rows of session q at positions pos0.. with next tokens toks[from..from + m] (rank.cuh draft_inputs). A
    /// token past the end of toks is 0: when an insert rule fires exactly at n_gen, a verify's draft step asks for the
    /// token after the last committed one. The C++ planner read it from past the end of its vector. The session is
    /// over and the row's output unused
    fn draft_rows(&mut self, q: i32, ev: i32, pos0: i32, toks: &[i32], from: usize, m: usize) {
        self.open(q, ev);
        for r in 0..m {
            let p = pos0 + r as i32;
            let tok = toks.get(from + r).copied().unwrap_or(0);
            self.r.push(Row { sess: q, tok, pos: p, spos: p + 2, tgt: -1 });
        }
        self.close();
    }
}

/// Why a call stopped: a hook failed (the C++ side holds its exception), or the planner refused (its message).
#[derive(Debug, PartialEq)]
pub enum Stop {
    Hook,
    Refused(String),
}
pub type Res<T> = Result<T, Stop>;

/// The engine's side of the planner (s2_batch.h Hooks). `has_*` is false for a member the C++ Hooks left empty.
pub trait Engine {
    /// the sampled token of every row of the step, into out (s.m() entries)
    fn run(&self, s: &StepBuf, out: &mut [i32]) -> Res<()>;
    fn has_round(&self) -> bool;
    fn round(&self, q: i32, n: i64, base: i32, a: i32, k: i32) -> Res<()>;
    fn has_prompt(&self) -> bool;
    fn prompt(&self, q: i32, m: i32, pos0: i32) -> Res<()>;
    fn has_emit(&self) -> bool;
    /// true: the session is finished
    fn emit(&self, q: i32, toks: &[i32], row: i32) -> Res<bool>;
    fn has_dfl(&self) -> bool;
    fn dfl(&self, r: &DflReq) -> Res<DflDrafts>;
    fn has_dfl_start(&self) -> bool;
    fn dfl_start(&self, q: i32) -> Res<i32>;
    fn has_lp(&self) -> bool;
    fn lp(&self, row: i32) -> Res<f32>;
    fn has_dsp(&self) -> bool {
        false
    }
    fn dsp(&self, _r: &DflReq) -> Res<DspDrafts> {
        Err(Stop::Refused("s2: dspine hook not set".into()))
    }
    fn has_dsp_start(&self) -> bool {
        false
    }
    fn dsp_start(&self, _q: i32) -> Res<i32> {
        Ok(0)
    }
    fn has_dsp_batch(&self) -> bool {
        false
    }
    fn dsp_batch(&self, _r: &crate::dsp_spec::DspBatchReq) -> Res<crate::dsp_spec::DspBatchDrafts> {
        Err(Stop::Refused("s2: no dsp_batch hook".into()))
    }
}

/// A session as admit() takes it (s2_batch.h Session, its insert rule flattened).
#[derive(Clone, Copy, Debug)]
pub struct SessIn<'a> {
    pub prompt: &'a [i32],
    pub first: i32,
    pub chunk: i32,
    pub n_gen: i32,
    pub dflash: bool,
    pub ins_after: i32,
    pub ins_unless: i32,
    pub ins_tokens: &'a [i32],
}

/// Per-session statistics (s2_batch.h Stats).
#[derive(Clone, Debug, PartialEq)]
pub struct Stats {
    pub rounds: i64,
    pub tokens: i64,
    pub drafted: i64,
    pub mtp_rounds: i64,
    pub switches: i64,
    pub inserted: i64,
    pub ngram_rounds: i64,
    pub ngram_drafted: i64,
    pub ngram_acc: i64,
    pub acc: Vec<i64>,
    pub dfl_rounds: i64,
    pub dfl_from: i32,
    pub dfl_lo: i32,
    pub dfl_warm: i32,
    pub promoted: i32,
}

impl Default for Stats {
    fn default() -> Self {
        Stats {
            rounds: 0,
            tokens: 0,
            drafted: 0,
            mtp_rounds: 0,
            switches: 0,
            inserted: 0,
            ngram_rounds: 0,
            ngram_drafted: 0,
            ngram_acc: 0,
            acc: Vec::new(),
            dfl_rounds: 0,
            dfl_from: -1,
            dfl_lo: -1,
            dfl_warm: 0,
            promoted: -1,
        }
    }
}

impl Stats {
    /// back to the defaults, keeping acc's buffer
    fn reset(&mut self) {
        let mut acc = std::mem::take(&mut self.acc);
        acc.clear();
        *self = Stats { acc, ..Stats::default() };
    }
}

/// A slot's session and its draft state (s2_batch.h Batch::St).
#[derive(Clone, Debug)]
pub struct St {
    pub first: i32,
    pub chunk: i32,
    pub n_gen: i32,
    pub dflash: bool,
    pub ins_after: i32,
    pub ins_unless: i32,
    pub ins_tokens: Vec<i32>,
    /// the prompt (tokens[..n]) and the committed tokens
    pub tokens: Vec<i32>,
    /// d[1..k]: drafts held for the next verify. dlm: their log-probabilities under the MTP head (NaN: unknown)
    pub d: Vec<i32>,
    pub dlm: Vec<f32>,
    pub n: i32,
    pub on: bool,
    pub done: bool,
    /// decode rounds so far (round 1's main step is DECODE1)
    pub rounds: i32,
    pub k: i32,
    /// on the DFlash2 drafter (until demote)
    pub dfl: bool,
    /// drafter choice: this round drafts with MTP
    pub mtp: bool,
    /// a pending probe's base position (-1: none); pd / pl its drafts
    pub pb: i32,
    pub pd: [i32; DFL_B],
    pub pl: [f32; DFL_B],
    pub since: i32,
    pub mn: i32,
    /// the lowest position the drafter holds context for
    pub lo: i32,
    /// GR8_DFL_REUSE: MTP rounds until the drafter's context reaches this position (0: none)
    pub warm: i32,
    /// the insert rule may still fire
    pub armed: bool,
    /// inserted tokens from this position on wait for their steps (-1: none)
    pub force: i32,
    /// DFlash2 drafts d1..d7 and their log-probabilities under the drafter
    pub dd: [i32; DFL_B],
    pub dl: [f32; DFL_B],
}

impl Default for St {
    fn default() -> Self {
        St {
            first: 0,
            chunk: 4,
            n_gen: 16,
            dflash: false,
            ins_after: -1,
            ins_unless: -1,
            ins_tokens: Vec::new(),
            tokens: Vec::new(),
            d: Vec::new(),
            dlm: Vec::new(),
            n: 0,
            on: false,
            done: false,
            rounds: 0,
            k: 0,
            dfl: false,
            mtp: false,
            pb: -1,
            pd: [0; DFL_B],
            pl: [0.0; DFL_B],
            since: 0,
            mn: 0,
            lo: 0,
            warm: 0,
            armed: false,
            force: -1,
            dd: [0; DFL_B],
            dl: [0.0; DFL_B],
        }
    }
}

impl St {
    /// `x = St()` keeping the vectors' buffers
    fn reset(&mut self) {
        let mut ins = std::mem::take(&mut self.ins_tokens);
        let mut tokens = std::mem::take(&mut self.tokens);
        let mut d = std::mem::take(&mut self.d);
        let mut dlm = std::mem::take(&mut self.dlm);
        ins.clear();
        tokens.clear();
        d.clear();
        dlm.clear();
        *self = St { ins_tokens: ins, tokens, d, dlm, ..St::default() };
    }
    fn active(&self) -> bool {
        self.on && !self.done && (self.tokens.len() as i64 - self.n as i64) < self.n_gen as i64
    }
    fn base(&self) -> i32 {
        self.tokens.len() as i32 - 1
    }
}

/// GR8_DFL_REUSE: what the drafter's KV ring holds (s2_batch.h Batch::Ring).
#[derive(Clone, Debug, PartialEq)]
pub struct Ring {
    pub q: i32,
    pub tok: Vec<i32>,
    pub lo: i32,
    pub end: i32,
    pub top: i32,
}

impl Default for Ring {
    fn default() -> Self {
        Ring { q: -1, tok: Vec::new(), lo: 0, end: 0, top: -1 }
    }
}

impl Ring {
    fn set(&mut self, q: i32, lo: i32, end: i32, top: i32) {
        self.q = q;
        self.tok.clear();
        self.lo = lo;
        self.end = end;
        self.top = top;
    }
}

/// GR8_S2_DSEL_TABLE (s2_batch.h DSelTable): the drafter choice's frozen cost table. Parsing stays C++.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DSelTable {
    pub v: [f64; VX + 1],
    pub d: f64,
    pub m: f64,
    pub e: f64,
    pub p: f64,
    pub g: f64,
    pub k: f64,
    pub n: f64,
    pub w: f64,
    pub r: f64,
}

impl Default for DSelTable {
    fn default() -> Self {
        DSelTable { v: [0.0; VX + 1], d: 0.0, m: 0.0, e: 0.0, p: 0.0, g: -1.0, k: 0.0, n: 0.0, w: 0.0, r: 0.0 }
    }
}

impl DSelTable {
    /// the verify ms of a fractional row count, linear between rows
    pub fn verify(&self, rows: f64) -> f64 {
        let rows = dmin(dmax(rows, 1.0), VX as f64);
        let a = (rows as i32).min(VX as i32 - 1);
        let au = a as usize;
        self.v[au] + (rows - a as f64) * (self.v[au + 1] - self.v[au])
    }
    /// a SpecLen's verify table, drafting ms and prior weight
    fn price(&self, s: &mut SpecLen, round: f64, each: f64) {
        s.table[1..=VX].copy_from_slice(&self.v[1..=VX]);
        s.draft_round = round;
        s.draft_each = each;
        if self.w > 0.0 {
            s.prior = self.w;
        }
    }
}

/// The drafter choice (s2_batch.h DSel): settings and the request's estimates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DSel {
    pub on: bool,
    pub dwell: i32,
    pub margin: f64,
    pub probe: i32,
    pub d: SpecLen,
    pub m: SpecLen,
    pub model: i32,
    pub tab: DSelTable,
    pub rn: f64,
    pub rc: f64,
    pub an: f64,
    pub ag: f64,
    pub prior: f64,
    pub dn: f64,
    pub dt: f64,
    pub dc: f64,
}

impl Default for DSel {
    fn default() -> Self {
        DSel {
            on: false,
            dwell: 8,
            margin: 0.15,
            probe: 4,
            d: SpecLen::default(),
            m: SpecLen::default(),
            model: 0,
            tab: DSelTable::default(),
            rn: 0.0,
            rc: 0.0,
            an: 0.0,
            ag: 0.0,
            prior: 1.0,
            dn: 0.0,
            dt: 0.0,
            dc: 0.0,
        }
    }
}

/// GR8_MTP_KSTOPB (s2_batch.h KStopB): each session's verified drafts in a shared round.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct KStopB {
    pub mode: i32,
    pub kmin: i32,
    /// [S][j], S 0..=slots, j 1..7
    pub tau: Vec<[f64; 8]>,
    pub widths: Vec<i32>,
    pub explore: i32,
}

impl KStopB {
    /// whether a shared round of s sessions may launch a main step of m rows (k: the MTP drafts)
    pub fn width(&self, s: i32, k: i32, m: i32) -> bool {
        if m < s * (self.kmin + 1) || m > s * (k + 1) {
            return false;
        }
        self.widths.is_empty() || m % (k + 1) == 0 || self.widths.contains(&m)
    }
}

/// GR8_MTP_KSTOP (s2_batch.h KStop).
#[derive(Clone, Debug, PartialEq)]
pub struct KStop {
    pub mode: i32,
    pub kmax: i32,
    pub tau: [f64; 4],
    pub seed3: f64,
    pub log: bool,
    pub solo: bool,
    pub b: KStopB,
}

impl Default for KStop {
    fn default() -> Self {
        KStop {
            mode: 0,
            kmax: 0,
            tau: [0.0, 0.0, 0.2, 0.5],
            seed3: 0.55,
            log: false,
            solo: false,
            b: KStopB::default(),
        }
    }
}

/// S2Cost: the step times that price a round for the adaptive draft count. flash: a session alone takes Flash's own
/// table, which the C++ fills from spec_len.h flash_cost
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cost {
    pub main0: f64,
    pub main_row: f64,
    pub draft0: f64,
    pub draft_sess: f64,
    pub chain0: f64,
    pub chain_sess: f64,
    pub flash: bool,
    pub flash_cost: SpecLen,
}

impl Default for Cost {
    fn default() -> Self {
        Cost {
            main0: 44.0,
            main_row: 7.0,
            draft0: 2.1,
            draft_sess: 0.25,
            chain0: 2.0,
            chain_sess: 0.15,
            flash: false,
            flash_cost: SpecLen::default(),
        }
    }
}

impl Cost {
    pub fn round(&self, s: i32, k: i32) -> f64 {
        if self.flash && s == 1 {
            return self.flash_cost.verify_ms(k + 1) + self.flash_cost.draft_ms(k);
        }
        self.main0
            + self.main_row * s as f64 * (k + 1) as f64
            + self.draft0
            + self.draft_sess * s as f64
            + (k - 1) as f64 * (self.chain0 + self.chain_sess * s as f64)
    }
}

/// GR8_DFL_REUSE (s2_batch.h DflReuse)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DflReuse {
    pub mode: i32,
    pub min: i32,
}

impl Default for DflReuse {
    fn default() -> Self {
        DflReuse { mode: 0, min: 256 }
    }
}

/// GR8_NGRAM (s2_batch.h NgramSrc): the table (None: off) and its round choice
pub struct NgramSrc {
    pub t: Option<NgramTable>,
    pub kmax: i32,
    pub kmin: i32,
    pub margin: f64,
    pub log: bool,
}

impl Default for NgramSrc {
    fn default() -> Self {
        NgramSrc { t: None, kmax: 7, kmin: 2, margin: 0.1, log: false }
    }
}

/// a slot list on the stack (sessions of a round, at most MAX_SLOTS)
#[derive(Clone, Copy)]
struct Slots {
    v: [i32; MAX_SLOTS],
    n: usize,
}

impl Slots {
    fn new() -> Self {
        Slots { v: [0; MAX_SLOTS], n: 0 }
    }
    fn push(&mut self, q: i32) {
        self.v[self.n] = q;
        self.n += 1;
    }
    fn as_slice(&self) -> &[i32] {
        &self.v[..self.n]
    }
    fn len(&self) -> usize {
        self.n
    }
    fn is_empty(&self) -> bool {
        self.n == 0
    }
}

/// libc snprintf for the GR8_MTP_LPLOG lines, so they keep the C++'s %g / %f / %a text (tools read them)
mod cfmt {
    use std::os::raw::{c_char, c_int};
    extern "C" {
        pub fn snprintf(s: *mut c_char, n: usize, fmt: *const c_char, ...) -> c_int;
    }
    macro_rules! cfmt {
        ($out:expr, $fmt:literal $(, $a:expr)*) => {{
            let mut b = [0u8; 256];
            let f = concat!($fmt, "\0").as_ptr() as *const std::os::raw::c_char;
            // SAFETY: the format is NUL-terminated and its conversions match the argument types
            let n = unsafe { $crate::planner::cfmt::snprintf(b.as_mut_ptr() as *mut _, b.len(), f $(, $a)*) };
            if n >= 0 && (n as usize) < b.len() {
                $out.push_str(std::str::from_utf8(&b[..n as usize]).unwrap_or(""));
            } else if n >= 0 {
                let mut v = vec![0u8; n as usize + 1];
                // SAFETY: as above, into a buffer of the length the first call asked for
                let m = unsafe { $crate::planner::cfmt::snprintf(v.as_mut_ptr() as *mut _, v.len(), f $(, $a)*) };
                v.truncate(m.max(0) as usize);
                $out.push_str(std::str::from_utf8(&v).unwrap_or(""));
            }
        }};
    }
    pub(crate) use cfmt;
}
use cfmt::cfmt;

/// a NUL-terminated copy for a %s
fn cstr(s: &str) -> std::ffi::CString {
    std::ffi::CString::new(s).unwrap_or_default()
}

fn stderr_line(s: &str) {
    use std::io::Write;
    let _ = std::io::stderr().write_all(s.as_bytes());
}

fn run_step<E: Engine>(e: &E, s: &StepBuf, out: &mut Vec<i32>) -> Res<()> {
    out.clear();
    out.resize(s.r.len(), 0);
    e.run(s, out)
}

/// the c tokens t a step sampled for the session (the verify's accepted ones and its bonus), committed with the insert
/// rule applied. Returns the tokens committed with the inserted ones, and how many of t
fn commit(x: &mut St, stats: &mut Stats, t: &[i32]) -> (i32, i32) {
    let c = t.len() as i32;
    let len = x.tokens.len() as i32 - x.n;
    let mut i = 0;
    while i < c {
        if x.armed && len + i == x.ins_after {
            break;
        }
        if t[i as usize] == x.ins_unless {
            x.armed = false;
        }
        x.tokens.push(t[i as usize]);
        i += 1;
    }
    let kept = i;
    if i == c {
        return (c, kept);
    }
    x.armed = false;
    let m = (x.ins_tokens.len() as i32).min(x.n_gen - (len + i)).max(0);
    let from = x.tokens.len() as i32;
    x.tokens.extend_from_slice(&x.ins_tokens[..m as usize]);
    stats.inserted += m as i64;
    if (x.tokens.len() as i32 - x.n) < x.n_gen {
        x.force = from;
    }
    (i + m, kept)
}

/// KStop mode 1: the probability that drafts 1..j are all right, as the MTP head sees them (NaN: 1)
fn kprob(x: &St, j: i32) -> f64 {
    let mut p = 1.0;
    for i in 1..=j.max(0) as usize {
        p *= if x.dlm[i].is_nan() { 1.0 } else { (x.dlm[i] as f64).exp() };
    }
    p
}

/// the drafts' log-probabilities the choice's estimates read: DFlash2's always; MTP's only under KStop
fn ng_lp(x: &St, m: bool, ks_mode: i32) -> Option<&[f32]> {
    if m {
        if ks_mode != 0 {
            Some(&x.dlm)
        } else {
            None
        }
    } else {
        Some(&x.dl)
    }
}

pub struct Batch<E: Engine> {
    pub e: E,
    k: i32,
    max_rows: i32,
    slots: usize,
    mtp_sessions: i32,
    sess_drafts: bool,
    adapt: bool,
    waterfill: bool,
    wf_margin: f64,
    pub wf_ng_shared_only: bool,
    pub wf_lp: [[f32; DFL_B]; MAX_SLOTS],
    dkv: i32,
    dfl_verify_cap: f64,
    par: bool,
    solo_engine: bool,
    fresh_spec: bool,
    pub dsl: SpecLen,
    pub sel: DSel,
    ks: KStop,
    reuse: DflReuse,
    ng: NgramSrc,
    pub ngd: SpecLen,
    pub ngm: SpecLen,
    pub ring: Ring,
    cost: Cost,
    pub sl: Vec<SpecLen>,
    pub round_no: i64,
    pub cur_round: i64,
    pub cur_active: i32,
    pub dsp_on: bool,
    pub dsp_kv: i32,
    pub dsp_sl: DspSpecLen,
    pub dsp_sel: DspSpecLen,
    pub dsp_start_cand: i32,
    pub dsp_lazy_dfl: bool,
    pub dsp_lazy_mtp: bool,
    pub dsp_fast_cal: f64,
    pub dsp_cont_p: bool,
    pub dsp_promote_warm: i32,
    pub dsp_det_debug: bool,
    pub dsp_mtp_handoff: f64,
    pub dsp_pld: i32,
    pub dsp_mtp_probe: i32,
    pub dsp_pld_min_ctx: i32,
    pub dsp_fix_dfl_sync: i32,
    pub dsp_dsel_ctx: bool,
    pub dsp_pld_val: i32,
    pub dsp_fc_dec: f64,
    pub dsp_fc_prior: f64,
    pub dsp_conc_max: i32,
    pub dsp_conc_mb: i32,
    pub dsp_conc_dms: f64,
    pub dsp_conc_m48_min_s: i32,
    dsp_conc_mtp: bool,
    dsp_conc_last_n: i32,
    dsp_conc_since: i32,
    dsp_conc_probe_n: i32,
    dsp_conc_dsp_tok: f64,
    dsp_conc_dsp_ms: f64,
    dsp_conc_mtp_tok: f64,
    dsp_conc_mtp_ms: f64,
    pub dsp_probe_extra: f64,
    pub dsp_age_r: f64,
    pub dsp_sn: f64,
    pub dsp_st_tok: f64,
    pub dsp_sc: f64,
    pub dsp_slots: Vec<DspSt>,
    pub dsp_pld_idx: Vec<PldIndex>,
    pub st: Vec<St>,
    pub stats: Vec<Stats>,
    // one step buffer and one output buffer per step kind: a round has a main, a draft and chain steps live at once
    sm: StepBuf,
    sd: StepBuf,
    sc: StepBuf,
    tm: Vec<i32>,
    td: Vec<i32>,
    tc: Vec<i32>,
}

impl<E: Engine> Batch<E> {
    /// K: the MTP drafts. slots: the planner's session slots, at most MAX_SLOTS. par and fresh_spec: GR8_DRAFT_PAR and
    /// GR8_S2_FRESH_SPEC as the C++ read them
    pub fn new(k: i32, max_rows: i32, slots: usize, par: bool, fresh_spec: bool, cost: Cost, e: E) -> Self {
        assert!(slots <= MAX_SLOTS, "s2: more slots than the planner holds");
        Batch {
            e,
            k,
            max_rows,
            slots,
            mtp_sessions: 0,
            sess_drafts: false,
            adapt: false,
            waterfill: false,
            wf_margin: 0.0,
            wf_ng_shared_only: false,
            wf_lp: [[f32::NAN; DFL_B]; MAX_SLOTS],
            dkv: DFL_B as i32 - 1,
            dfl_verify_cap: 0.0,
            par,
            solo_engine: true,
            fresh_spec,
            dsl: SpecLen::default(),
            sel: DSel::default(),
            ks: KStop::default(),
            reuse: DflReuse::default(),
            ng: NgramSrc::default(),
            ngd: SpecLen::default(),
            ngm: SpecLen::default(),
            ring: Ring::default(),
            cost,
            sl: vec![SpecLen::default(); slots],
            round_no: 0,
            cur_round: -1,
            cur_active: 0,
            dsp_on: false,
            dsp_kv: DSP_KX as i32,
            dsp_sl: DspSpecLen::default(),
            dsp_sel: DspSpecLen::default(),
            dsp_start_cand: 0,
            dsp_lazy_dfl: false,
            dsp_lazy_mtp: false,
            dsp_fast_cal: 0.0,
            dsp_cont_p: false,
            dsp_promote_warm: 24,
            dsp_det_debug: false,
            dsp_mtp_handoff: 0.0,
            dsp_pld: 0,
            dsp_mtp_probe: 0,
            dsp_pld_min_ctx: 0,
            dsp_fix_dfl_sync: 0,
            dsp_dsel_ctx: false,
            dsp_pld_val: 0,
            dsp_fc_dec: 0.0,
            dsp_fc_prior: 0.0,
            dsp_conc_max: 0,
            dsp_conc_mb: 32,
            dsp_conc_dms: 0.0,
            dsp_conc_m48_min_s: 5,
            dsp_conc_mtp: false,
            dsp_conc_last_n: 0,
            dsp_conc_since: 0,
            dsp_conc_probe_n: 0,
            dsp_conc_dsp_tok: 0.0,
            dsp_conc_dsp_ms: 0.0,
            dsp_conc_mtp_tok: 0.0,
            dsp_conc_mtp_ms: 0.0,
            dsp_probe_extra: 6.5,
            dsp_age_r: 0.95,
            dsp_sn: 0.0,
            dsp_st_tok: 0.0,
            dsp_sc: 0.0,
            dsp_slots: vec![DspSt::default(); slots],
            dsp_pld_idx: vec![PldIndex::default(); slots],
            st: vec![St::default(); slots],
            stats: vec![Stats::default(); slots],
            sm: StepBuf::default(),
            sd: StepBuf::default(),
            sc: StepBuf::default(),
            tm: Vec::new(),
            td: Vec::new(),
            tc: Vec::new(),
        }
    }

    pub fn slots(&self) -> usize {
        self.slots
    }

    pub fn set_mtp_sessions(&mut self, n: i32) {
        self.mtp_sessions = n;
    }
    pub fn set_solo_engine(&mut self, on: bool) { self.solo_engine = on; }
    pub fn set_sess_drafts(&mut self, on: bool) {
        self.sess_drafts = on;
    }
    /// Boot captures every width up to max_rows reachable by the shared proposal pool.
    pub fn set_waterfill(&mut self, on: bool, margin: f64) -> Res<()> {
        if !margin.is_finite() || margin < 0.0 || (on && (self.max_rows > 64 || self.k > 7)) {
            return Err(Stop::Refused("shared waterfill: finite nonnegative margin, max rows <= 64, drafts <= 7".into()));
        }
        self.waterfill = on;
        self.wf_margin = margin;
        if on {
            // Reserve the widest possible round at boot, not on a later explore/acceptance change.
            for s in [&mut self.sm, &mut self.sd, &mut self.sc] {
                s.sess.reserve(self.slots);
                s.row0.reserve(self.slots);
                s.rows.reserve(self.slots);
                s.ctx.reserve(self.slots);
                s.ev.reserve(self.slots);
                s.r.reserve(self.max_rows as usize);
            }
            for t in [&mut self.tm, &mut self.td, &mut self.tc] { t.reserve(self.max_rows as usize); }
        }
        Ok(())
    }

    pub fn set_adapt(&mut self, on: bool) {
        self.adapt = on;
    }
    pub fn set_draft_par(&mut self, on: bool) {
        self.par = on;
    }
    pub fn set_fresh_spec(&mut self, on: bool) {
        self.fresh_spec = on;
    }
    pub fn dflash(&mut self, kv: i32, sl: SpecLen) {
        self.dkv = kv;
        self.dsl = sl;
    }
    pub fn set_dfl_verify_cap(&mut self, cap: f64) {
        self.dfl_verify_cap = if cap.is_finite() && cap > 0.0 { cap.min(1.0) } else { 0.0 };
    }
    pub fn dspine(&mut self, cfg: &CDspCfg) {
        self.dsp_on = cfg.on;
        self.dsp_kv = cfg.kv.clamp(1, DSP_KX as i32);
        let table_long = if cfg.table_long[1] > 0.0 { cfg.table_long } else { cfg.table };
        let mut sl = DspSpecLen {
            on: cfg.adaptive,
            draft_round: cfg.draft_round,
            table: cfg.table,
            table_long,
            ..DspSpecLen::default()
        };
        if cfg.n_levels > 0 {
            let n = (cfg.n_levels as usize).min(cfg.levels.len());
            sl.set_levels(&cfg.levels[..n]);
        } else {
            let lv: Vec<i32> = (1..=self.dsp_kv).collect();
            sl.set_levels(&lv);
        }
        self.dsp_sl = sl;
        self.dsp_sel = sl.fresh();
        self.dsp_sel.on = true;
        self.dsp_start_cand = cfg.start_cand;
        self.dsp_lazy_dfl = cfg.lazy_dfl;
        self.dsp_lazy_mtp = cfg.lazy_mtp;
        self.dsp_fast_cal = if cfg.fast_cal.is_finite() && cfg.fast_cal > 0.0 { cfg.fast_cal } else { 0.0 };
        self.dsp_cont_p = cfg.cont_p;
        self.dsp_promote_warm = if cfg.promote_warm >= 1 { cfg.promote_warm } else { 24 };
        if cfg.bucket_decay.is_finite() && cfg.bucket_decay >= 0.5 && cfg.bucket_decay <= 1.0 {
            self.dsp_sl.bucket_decay = cfg.bucket_decay;
            self.dsp_sel.bucket_decay = cfg.bucket_decay;
        }
        let dlp = if !cfg.det_debug && cfg.direct_lp.is_finite() && cfg.direct_lp > 0.0 {
            cfg.direct_lp.clamp(0.01, 10.0)
        } else {
            0.0
        };
        self.dsp_sl.direct_lp = dlp;
        self.dsp_sel.direct_lp = dlp;
        let psl = if !cfg.det_debug && dlp > 0.0 && cfg.pos_slope.is_finite() && cfg.pos_slope != 0.0 {
            cfg.pos_slope.clamp(-0.15, 0.15)
        } else {
            0.0
        };
        self.dsp_sl.pos_slope = psl;
        self.dsp_sel.pos_slope = psl;
        self.dsp_det_debug = cfg.det_debug;
        self.dsp_mtp_handoff = if !self.dsp_det_debug && cfg.mtp_handoff.is_finite() && cfg.mtp_handoff > 0.0 {
            cfg.mtp_handoff
        } else {
            0.0
        };
        self.dsp_pld = if !self.dsp_det_debug && cfg.pld > 0 { cfg.pld.clamp(6, 64) } else { 0 };
        self.dsp_mtp_probe = if !self.dsp_det_debug && cfg.mtp_probe > 0 { cfg.mtp_probe.clamp(1, 256) } else { 0 };
        self.dsp_pld_min_ctx = if !self.dsp_det_debug && cfg.pld_min_ctx > 0 { cfg.pld_min_ctx.clamp(1, 65536) } else { 0 };
        self.dsp_fix_dfl_sync = if !self.dsp_det_debug && cfg.fix_dfl_sync > 0 { cfg.fix_dfl_sync.clamp(1, 65536) } else { 0 };
        self.dsp_dsel_ctx = !self.dsp_det_debug && cfg.dsel_ctx;
        self.dsp_pld_val = if !self.dsp_det_debug && cfg.pld_val > 0 { cfg.pld_val.clamp(6, 32) } else { 0 };
        self.dsp_fc_dec = if !self.dsp_det_debug && cfg.fc_dec.is_finite() && cfg.fc_dec > 0.0 { cfg.fc_dec.clamp(0.10, 0.99) } else { 0.0 };
        self.dsp_fc_prior = if !self.dsp_det_debug && cfg.fc_prior.is_finite() && cfg.fc_prior > 0.0 { cfg.fc_prior.clamp(0.05, 10.0) } else { 0.0 };
        self.dsp_conc_max = if !self.dsp_det_debug && cfg.conc_max >= 2 { cfg.conc_max.clamp(2, DSP_BATCH_MAX as i32) } else { 0 };
        self.dsp_conc_mb = if cfg.conc_mb >= 16 { cfg.conc_mb.min(self.max_rows) } else { 32.min(self.max_rows) };
        self.dsp_conc_dms = if cfg.conc_dms.is_finite() && cfg.conc_dms > 0.0 { cfg.conc_dms } else { 0.0 };
        self.dsp_conc_m48_min_s = cfg.conc_m48_min_s.clamp(0, DSP_BATCH_MAX as i32);
        self.dsp_sl.conc_slope = if cfg.conc_slope.is_finite() && cfg.conc_slope > 0.0 { cfg.conc_slope } else { 0.65 };
        self.dsp_sl.conc_v16 = if cfg.conc_v16.is_finite() && cfg.conc_v16 > 0.0 { cfg.conc_v16 } else { 0.0 };
        if self.dsp_conc_max >= 2 {
            for s in [&mut self.sm, &mut self.sd, &mut self.sc] {
                s.sess.reserve(self.slots);
                s.row0.reserve(self.slots);
                s.rows.reserve(self.slots);
                s.ctx.reserve(self.slots);
                s.ev.reserve(self.slots);
                s.r.reserve(self.max_rows as usize);
            }
            for t in [&mut self.tm, &mut self.td, &mut self.tc] {
                t.reserve(self.max_rows as usize);
            }
        }
        if self.dsp_det_debug {
            self.dsp_sl.on = false;
            self.dsp_sl.direct_lp = 0.0;
            self.dsp_sel.direct_lp = 0.0;
            self.dsp_sl.pos_slope = 0.0;
            self.dsp_sel.pos_slope = 0.0;
            self.dsp_fast_cal = 0.0;
            self.dsp_cont_p = false;
            self.fresh_spec = true;
        }
        self.dsp_probe_extra = cfg.probe_extra;
        self.dsp_age_r = cfg.age_r;
    }
    fn dsp_pld_try(&mut self, qu: usize) -> Option<(i32, [i32; DSP_B])> {
        if self.dsp_pld <= 0 || self.dsp_det_debug || !self.st[qu].ins_tokens.is_empty() {
            return None;
        }
        let x = &self.st[qu];
        if self.dsp_pld_min_ctx > 0 && x.n < self.dsp_pld_min_ctx {
            return None;
        }
        let gen = (x.tokens.len() as i32 - x.n).max(0);
        let rem = (x.n_gen - gen).max(0);
        if rem < 5 {
            return None;
        }
        let max_k = self.dsp_kv.min(rem - 1).min(DSP_KX as i32) as usize;
        let p_min = self.dsp_pld as usize;
        let g_min = (p_min * 2).max(32);
        self.dsp_pld_idx[qu].lookup(&x.tokens, x.n as usize, p_min, g_min, max_k)
    }
    fn dsp_pld_val_try(&mut self, qu: usize) -> Option<(i32, [i32; DSP_B])> {
        if self.dsp_pld_val <= 0 || self.dsp_det_debug || !self.st[qu].ins_tokens.is_empty() {
            return None;
        }
        let x = &self.st[qu];
        if self.dsp_pld_min_ctx > 0 && x.n < self.dsp_pld_min_ctx {
            return None;
        }
        let gen = (x.tokens.len() as i32 - x.n).max(0);
        let rem = (x.n_gen - gen).max(0);
        if rem < 5 {
            return None;
        }
        let max_k = self.dsp_kv.min(rem - 1).min(DSP_KX as i32) as usize;
        let p_min = self.dsp_pld_val as usize;
        let g_min = (p_min * 2).max(16);
        let (pk, match_len, ptok) = self.dsp_pld_idx[qu].lookup_len(&x.tokens, x.n as usize, p_min, g_min, max_k)?;
        let sd = &self.dsp_slots[qu].sd;
        if ptok[1] != sd[1] {
            return None;
        }
        let k_use = if pk >= 2 && ptok[2] == sd[2] {
            pk
        } else {
            pk.min((match_len as i32).max(8))
        };
        Some((k_use, ptok))
    }
    pub fn dsp_stats(&self, q: i32) -> CDspStats {
        let d = &self.dsp_slots[q as usize];
        CDspStats {
            dsp_rounds: d.dsp_rounds,
            dsp_drafted: d.dsp_drafted,
            dsp_tokens: d.dsp_tokens,
            cand: d.cand,
            pld_rounds: d.pld_rounds,
            pld_tokens: d.pld_tokens,
        }
    }
    pub fn dsel(&mut self, d: DSel) {
        self.sel = d;
        self.price();
        let ks = self.ks.clone();
        self.kstop(ks);
    }
    /// solo MTP rounds' draft count (KStop). Mode 2 sets DSel::m's levels and third-position seed
    pub fn kstop(&mut self, k: KStop) {
        self.ks = k;
        if self.ks.mode != 2 {
            return;
        }
        let lv: Vec<i32> = (1..=self.kmax()).collect();
        self.sel.m.set_levels(&lv);
        self.sel.m.seed[3] = self.ks.seed3;
    }
    pub fn dfl_reuse(&mut self, r: DflReuse) {
        self.reuse = r;
    }
    /// the n-gram source. With a table it refuses kmin and kmax outside 1 <= kmin <= kmax <= 7
    pub fn ngram(&mut self, n: NgramSrc) -> Res<()> {
        if n.t.is_some() && (n.kmin < 1 || n.kmax < n.kmin || n.kmax > DFL_B as i32 - 1) {
            return Err(Stop::Refused("s2: ngram: 1 <= kmin <= kmax <= 7".into()));
        }
        self.ng = n;
        self.ng_fresh();
        Ok(())
    }

    pub fn mtp_max_sess(&self) -> i32 {
        if self.k <= 0 {
            return 0;
        }
        if self.sess_drafts {
            return sess_drafts_max(self.k, self.max_rows, self.slots as i32);
        }
        if self.mtp_sessions > 0 {
            (self.max_rows / (self.k + 1)).min(self.mtp_sessions)
        } else {
            self.max_rows / (self.k + 1)
        }
    }

    pub fn active(&self, q: i32) -> bool {
        self.st[q as usize].active()
    }
    pub fn finished(&self, q: i32) -> bool {
        self.st[q as usize].on && !self.active(q)
    }
    pub fn length(&self, q: i32) -> i32 {
        self.st[q as usize].tokens.len() as i32
    }
    /// the session's generated tokens (as mtp_sequence returns them)
    pub fn result(&self, q: i32) -> &[i32] {
        let x = &self.st[q as usize];
        let len = x.tokens.len();
        let e = x.n as i64 + x.n_gen as i64;
        // admit() takes any n_gen. The C++ added a negative one to size_t, and n + n_gen < 0 wrapped to every token
        let end = if e < 0 { len } else { len.min(e as usize) };
        &x.tokens[(x.n as usize).min(end)..end]
    }
    pub fn cancel(&mut self, q: i32) {
        let x = &mut self.st[q as usize];
        x.done = true;
        x.on = false;
    }
    pub fn release(&mut self, q: i32) {
        self.st[q as usize].on = false;
    }
    /// the round log's state record. Per slot: on, active, finished, length, the committed tokens' FNV-1a and the
    /// inserted count
    pub fn state(&self, out: &mut [u64]) {
        for q in 0..self.slots {
            let x = &self.st[q];
            let mut h: u64 = 1469598103934665603;
            for &t in &x.tokens {
                h ^= t as u32 as u64;
                h = h.wrapping_mul(1099511628211);
            }
            let o = &mut out[6 * q..6 * q + 6];
            o[0] = x.on as u64;
            o[1] = self.active(q as i32) as u64;
            o[2] = self.finished(q as i32) as u64;
            o[3] = x.tokens.len() as u64;
            o[4] = h;
            o[5] = self.stats[q].inserted as u64;
        }
    }

    fn all_active(&self) -> Slots {
        let mut all = Slots::new();
        for q in 0..self.slots as i32 {
            if self.active(q) {
                all.push(q);
            }
        }
        all
    }

    pub fn admit(&mut self, qs: &[i32], ss: &[SessIn]) -> Res<()> {
        if qs.len() != ss.len() {
            return Err(Stop::Refused("s2: admit: slots and sessions differ in count".into()));
        }
        let existing = self.all_active().len();
        let allow_mtp = self.k > 0 && (existing + qs.len()) as i64 <= self.mtp_max_sess() as i64;
        let mut live = Slots::new();
        for (k, &q) in qs.iter().enumerate() {
            if q < 0 || q as usize >= self.slots || self.st[q as usize].on {
                return Err(Stop::Refused(format!("s2: admit: slot {q} is out of range or in use")));
            }
            if !self.prompt(q, &ss[k], allow_mtp)? || self.st[q as usize].force >= 0 {
                continue;
            }
            if !self.st[q as usize].dfl {
                live.push(q);
            } else if self.st[q as usize].mtp {
                self.kchain(q, TAIL)?; // GR8_DFL_REUSE warm-up: d[2..K] for its first round
            }
        }
        let all = self.all_active();
        if !allow_mtp || all.len() as i64 > self.mtp_max_sess() as i64 {
            for &q in live.as_slice() {
                self.st[q as usize].k = 0;
            }
        } else if self.ksolo(all.len()) && live.len() == 1 {
            self.kchain(live.v[0], TAIL)?;
        } else {
            let evs = [TAIL; MAX_SLOTS];
            let kc = self.choose(all.as_slice());
            self.chain(live.as_slice(), &evs[..live.len()], kc, 1)?;
        }
        Ok(())
    }

    /// DS41 prefill pack: one main step takes every session's one owed prompt row, then one draft and the chain
    pub fn admit_packed_tail(&mut self, qs: &[i32], ss: &[SessIn]) -> Res<()> {
        if qs.len() < 2 || qs.len() > self.slots || qs.len() != ss.len() || qs.len() as i64 > self.max_rows as i64 {
            return Err(Stop::Refused("s2: packed tail count/width invalid".into()));
        }
        let mut seen = [false; MAX_SLOTS];
        for (i, &q) in qs.iter().enumerate() {
            let p = &ss[i];
            if q < 0
                || q as usize >= self.slots
                || seen[q as usize]
                || self.st[q as usize].on
                || p.prompt.len() < 2
                || p.first as i64 != p.prompt.len() as i64 - 1
                || p.chunk < 1
                || p.n_gen < 1
                || p.dflash
            {
                return Err(Stop::Refused("s2: packed tail slot or prompt invalid".into()));
            }
            seen[q as usize] = true;
        }
        self.sm.begin(MAIN, -1, 0).event = TAIL;
        for (i, &q) in qs.iter().enumerate() {
            let p = &ss[i];
            self.start_prompt(q, p)?;
            let pos = p.prompt.len() as i32 - 1;
            self.sm.open(q, TAIL);
            self.sm.r.push(Row { sess: q, tok: p.prompt[pos as usize], pos, spos: pos + 1, tgt: -1 });
            self.sm.close();
        }
        self.sm.cls = row_class(self.sm.m());
        self.check(&self.sm)?;
        run_step(&self.e, &self.sm, &mut self.tm)?;
        let mut drafted = Slots::new();
        for (i, &q) in qs.iter().enumerate() {
            let row = self.sm.row0[i];
            let qu = q as usize;
            if self.e.has_prompt() {
                self.e.prompt(q, 1, self.st[qu].n - 1)?;
            }
            let (c, _) = commit(&mut self.st[qu], &mut self.stats[qu], &self.tm[row as usize..row as usize + 1]);
            let x = &self.st[qu];
            if self.e.has_emit() && self.e.emit(q, &x.tokens[x.n as usize..(x.n + c) as usize], row)? {
                self.st[qu].done = true;
                continue;
            }
            drafted.push(q);
        }
        let all = self.all_active();
        let allow_mtp = self.k > 0 && !drafted.is_empty() && all.len() as i64 <= self.mtp_max_sess() as i64;
        if allow_mtp {
            self.sd.begin(DRAFT, -1, 0).event = TAIL;
            for &q in drafted.as_slice() {
                let x = &self.st[q as usize];
                self.sd.draft_rows(q, TAIL, x.n - 1, &x.tokens, x.n as usize, 1);
            }
            self.sd.cls = row_class(self.sd.m());
            self.check(&self.sd)?;
            run_step(&self.e, &self.sd, &mut self.td)?;
            for (i, &q) in drafted.as_slice().iter().enumerate() {
                let row = self.sd.row0[i];
                let lp = self.dlp(q as usize, 1, row)?;
                let x = &mut self.st[q as usize];
                x.d[1] = self.td[row as usize];
                x.dlm[1] = lp;
            }
        }
        let mut live = Slots::new();
        for &q in drafted.as_slice() {
            if self.st[q as usize].force < 0 {
                live.push(q);
            }
        }
        if !allow_mtp {
            for &q in live.as_slice() {
                self.st[q as usize].k = 0;
            }
        } else if self.ksolo(all.len()) && live.len() == 1 {
            self.kchain(live.v[0], TAIL)?;
        } else {
            let evs = [TAIL; MAX_SLOTS];
            let kc = self.choose(all.as_slice());
            self.chain(live.as_slice(), &evs[..live.len()], kc, 1)?;
        }
        Ok(())
    }

    /// GR8_DFL_REUSE=2: session q, the only active one and drafting with MTP, takes the drafter before the next round
    pub fn promote(&mut self, q: i32) {
        let qu = q as usize;
        {
            let x = &self.st[qu];
            let has_blk = self.e.has_dfl() || (self.dsp_on && self.e.has_dsp());
            if self.reuse.mode < 2 || !has_blk || !self.active(q) || x.dfl || x.force >= 0 {
                return;
            }
        }
        let active_n = (0..self.slots as i32).filter(|&o| o != q && self.active(o)).count() + 1;
        let solo_prom = active_n == 1;
        if !solo_prom && !(self.dsp_on && self.dsp_conc_max >= 2 && self.e.has_dsp_batch() && active_n <= self.dsp_conc_max as usize && self.dsp_slots[qu].ring_ready) {
            return;
        }
        let min_warm = if self.dsp_on { self.dsp_promote_warm.max(1) } else { 1 };
        let x = &mut self.st[qu];
        x.dfl = true;
        x.mtp = true;
        x.lo = x.tokens.len() as i32 - 1;
        x.warm = x.lo + self.reuse.min.max(min_warm);
        x.pb = -1;
        x.since = 0;
        x.mn = 0;
        let (lo, warm) = (x.lo, x.warm);
        if solo_prom {
            if self.sel.on {
                self.restart();
            }
            if self.ng.t.is_some() {
                self.ng_fresh();
            }
        }
        let s = &mut self.stats[qu];
        let want_acc = if self.dsp_on { DSP_B } else { DFL_B };
        if s.acc.len() < want_acc {
            s.acc.resize(want_acc, 0);
        }
        if self.dsp_on {
            let keep_ring = !solo_prom && self.dsp_slots[qu].ring_ready;
            let prev_lo = self.dsp_slots[qu].lo;
            self.dsp_slots[qu].reset();
            self.dsp_pld_idx[qu].clear();
            self.dsp_slots[qu].cand = if keep_ring { CAND_DSP } else { CAND_MTP };
            self.dsp_slots[qu].lo = if keep_ring { prev_lo } else { lo };
            self.dsp_slots[qu].ring_ready = keep_ring;
            self.dsp_slots[qu].dfl_synced = if keep_ring { false } else { !self.dsp_lazy_dfl };
        }
        s.promoted = lo;
        s.dfl_lo = lo;
        s.dfl_warm = warm;
        self.ring.set(q, lo, lo, lo - 1);
    }

    /// Replay any lazily-deferred MTP DRAFT rows for slot q from GPU mtp_x_ring (via dsp phase=3).
    fn sync_mtp(&mut self, q: i32) -> Res<()> {
        let qu = q as usize;
        let from = self.dsp_slots[qu].mtp_defer_from;
        let to = self.dsp_slots[qu].mtp_defer_to;
        if from < 0 || to <= from || self.k <= 0 {
            self.dsp_slots[qu].mtp_defer_from = -1;
            self.dsp_slots[qu].mtp_defer_to = -1;
            return Ok(());
        }
        let max_m = (self.max_rows as i32).min(16).max(1);
        let (cur_round, cur_active) = (self.cur_round, self.cur_active);
        let mut p0 = from;
        while p0 < to {
            let m = max_m.min(to - p0);
            if self.e.has_dsp() {
                let copy_req = DflReq { sess: q, rows: m, pos0: p0, tok0: 0, lo: 0, query: false, phase: 3 };
                self.e.dsp(&copy_req)?;
            }
            self.sd.begin(DRAFT, cur_round, cur_active).event = ROUND;
            {
                let x = &self.st[qu];
                self.sd.draft_rows(q, ROUND, p0, &x.tokens, (p0 + 1) as usize, m as usize);
            }
            self.sd.cls = row_class(self.sd.m());
            self.check(&self.sd)?;
            run_step(&self.e, &self.sd, &mut self.td)?;
            p0 += m;
            if p0 == to {
                self.st[qu].d[1] = self.td[(m - 1) as usize];
                let lp = self.dlp(qu, 1, m - 1)?;
                self.st[qu].dlm[1] = lp;
            }
        }
        self.dsp_slots[qu].mtp_defer_from = -1;
        self.dsp_slots[qu].mtp_defer_to = -1;
        Ok(())
    }

    /// a second session is resident: every DFlash2 session goes to MTP (the K-1 chain steps), before the next round
    pub fn demote(&mut self) -> Res<()> {
        for q in 0..self.slots as i32 {
            let qu = q as usize;
            if self.st[qu].dfl && self.active(q) {
                if self.dsp_on && self.dsp_slots[qu].mtp_hole {
                    self.st[qu].dfl = false;
                    self.st[qu].k = 0;
                    self.st[qu].mtp = false;
                } else {
                    if self.dsp_on && self.dsp_slots[qu].mtp_defer_from >= 0 {
                        self.sync_mtp(q)?;
                    }
                    self.st[qu].dfl = false;
                    if !self.st[qu].mtp && self.st[qu].force < 0 {
                        self.chain(&[q], &[ROUND], self.k, 1)?;
                    } else if self.st[qu].k < self.k && self.st[qu].force < 0 {
                        let j0 = self.st[qu].k;
                        self.chain(&[q], &[ROUND], self.k, j0)?;
                    }
                    self.st[qu].mtp = false;
                }
                if self.dsp_on {
                    self.dsp_slots[qu].cand = CAND_MTP;
                    self.dsp_slots[qu].spb = -1;
                    self.dsp_slots[qu].pld_k = 0;
                    self.dsp_slots[qu].pld_tier = 0;
                    self.dsp_slots[qu].dsp_have = false;
                    self.dsp_slots[qu].dsp_have_k = 0;
                    self.dsp_pld_idx[qu].clear();
                }
            }
        }
        Ok(())
    }

    /// one decode round of the active sessions of `order`. false: none was active and nothing ran
    pub fn round(&mut self, order: &[i32]) -> Res<bool> {
        let mut act = Slots::new();
        for &q in order {
            if self.active(q) {
                if act.len() == MAX_SLOTS {
                    return Err(Stop::Refused("s2: round: more sessions than slots".into()));
                }
                act.push(q);
            }
        }
        if act.is_empty() {
            return Ok(false);
        }
        // With a session cap a round past mtp_max_sess() drafts nothing, so it needs one row a session
        let rows = if self.mtp_sessions > 0 || ((self.waterfill || self.dsp_conc_max >= 2) && act.len() >= 2) { act.len() as i64 } else { act.len() as i64 * (self.k as i64 + 1) };
        if rows > self.max_rows as i64 {
            return Err(Stop::Refused(format!(
                "s2: {} sessions need {} rows > max rows {}",
                act.len(),
                rows,
                self.max_rows
            )));
        }
        self.cur_round = self.round_no;
        self.round_no += 1;
        self.cur_active = act.len() as i32;
        for &q in act.as_slice() {
            if self.st[q as usize].force >= 0 {
                self.forced(q)?;
            }
        }
        let mut live = Slots::new();
        for &q in act.as_slice() {
            if self.active(q) {
                live.push(q);
            }
        }
        if live.is_empty() {
            self.cur_round = -1;
            self.cur_active = 0;
            return Ok(true);
        }
        if live.len() == 1 && self.st[live.v[0] as usize].dfl && self.solo_engine {
            self.dsp_conc_dsel_reset(0);
            if self.dsp_on {
                self.round_dfl_tandem(live.v[0])?;
            } else {
                self.round_dfl(live.v[0])?;
            }
        } else {
            let keep_dsp = self.dsp_on
                && self.dsp_conc_max >= 2
                && self.e.has_dsp_batch()
                && live.len() >= 2
                && live.len() <= self.dsp_conc_max as usize;
            if !keep_dsp {
                self.dsp_conc_dsel_reset(0);
                self.demote()?;
            } else {
                for &q in live.as_slice() {
                    // Solo lazy MTP skipped DRAFT rows for this slot; mark an MTP KV hole
                    // before clearing solo-only replay state so MTP DRAFT never runs past draft_end.
                    let ds = &mut self.dsp_slots[q as usize];
                    if ds.mtp_defer_from >= 0 {
                        ds.mtp_hole = true;
                        ds.mtp_defer_from = -1;
                        ds.mtp_defer_to = -1;
                    }
                }
            }
            if self.ks.solo && live.len() > 1 && !self.waterfill && !keep_dsp {
                self.complete(live.as_slice())?;
            }
            self.round_all(live.as_slice())?;
        }
        self.cur_round = -1;
        self.cur_active = 0;
        Ok(true)
    }

    fn dsp_conc_dsel_reset(&mut self, n_act: i32) {
        self.dsp_conc_mtp = false;
        self.dsp_conc_last_n = n_act;
        self.dsp_conc_since = 0;
        self.dsp_conc_probe_n = 0;
        self.dsp_conc_dsp_tok = 0.0;
        self.dsp_conc_dsp_ms = 0.0;
        self.dsp_conc_mtp_tok = 0.0;
        self.dsp_conc_mtp_ms = 0.0;
    }

    fn dsp_conc_prob(&self, qu: usize, j: usize, lp: f32) -> f64 {
        let mr = if self.dsp_fast_cal > 0.0 {
            let ds = &self.dsp_slots[qu];
            let (prior, lo, hi) = if self.dsp_sl.direct_lp > 0.0 { (1.0, 0.22, 4.25) } else { (4.0, 0.65, 1.80) };
            let raw = ((ds.cal_miss_got + prior) / (ds.cal_miss_pred + prior)).clamp(lo, hi);
            1.0 + self.dsp_fast_cal * (raw - 1.0)
        } else {
            1.0
        };
        self.dsp_sl.cond_cal(j, lp, mr, self.dsp_cont_p).clamp(0.01, 0.999)
    }

    #[allow(clippy::too_many_arguments)]
    fn shared_pool_dsp(
        &self,
        act: &[i32],
        conc_dsp: bool,
        tok: &mut [[i32; DSP_B]; MAX_SLOTS],
        prob: &mut [[f64; DSP_B]; MAX_SLOTS],
        avail: &mut [i32; MAX_SLOTS],
        ng_used: &mut [[bool; DSP_B]; MAX_SLOTS],
        dsp_used: &mut [bool; MAX_SLOTS],
    ) -> i32 {
        let mut n_dsp = 0i32;
        let max_extra = (self.max_rows - act.len() as i32).max(0) as usize;
        for &q in act {
            let qu = q as usize;
            let x = &self.st[qu];
            let ds = &self.dsp_slots[qu];
            if conc_dsp && !self.dsp_conc_mtp && x.dfl && ds.dsp_have && ds.dsp_have_k > 0 {
                let cap = ds.dsp_have_k.min(self.dsp_kv).clamp(0, DSP_KX as i32) as usize;
                let cap = cap.min(max_extra);
                for j in 1..=cap {
                    tok[qu][j] = ds.sd[j];
                    prob[qu][j] = if ds.pld_k > 0 && (j as i32) <= ds.pld_k {
                        if ds.pld_tier == 1 { 0.96 } else { 0.92 }
                    } else {
                        self.dsp_conc_prob(qu, j, ds.sl[j])
                    };
                    ng_used[qu][j] = false;
                }
                avail[qu] = cap as i32;
                dsp_used[qu] = true;
                n_dsp += 1;
                continue;
            }
            let mtp = if self.dsp_on && ds.mtp_hole { 0 } else { x.k.min(self.k).clamp(0, 7) as usize };
            let cap = if self.ng.t.is_some() { self.ng.kmax.max(mtp as i32).min(7) as usize } else { mtp };
            let cap = cap.min(max_extra);
            let mut ctx = [0; crate::ngram::NMAX + DFL_B];
            let start = x.tokens.len().saturating_sub(crate::ngram::NMAX);
            let mut len = x.tokens.len() - start;
            ctx[..len].copy_from_slice(&x.tokens[start..]);
            let mut same = true;
            for j in 1..=cap {
                let mp = if same && j <= mtp { Some((x.d[j], self.shared_prob(qu, j, self.wf_lp[qu][j]))) } else { None };
                let np = self.ng.t.as_ref().and_then(|t| {
                    if j > self.ng.kmax as usize { return None; }
                    t.next(&ctx[..len]).map(|(v, p)| (v, t.conf(p).clamp(0.0, 1.0)))
                });
                let (v, p, ng) = match (mp, np) {
                    (Some((mv, mp_p)), Some((nv, np_p))) => {
                        if nv == mv { (mv, mp_p.max(np_p), false) }
                        else if np_p > mp_p { same = false; (nv, np_p, true) }
                        else { (mv, mp_p, false) }
                    }
                    (Some((mv, mp_p)), None) => (mv, mp_p, false),
                    (None, Some((nv, np_p))) => { same = false; (nv, np_p, true) }
                    (None, None) => break,
                };
                tok[qu][j] = v;
                prob[qu][j] = p;
                ng_used[qu][j] = ng;
                avail[qu] = j as i32;
                ctx[len] = v;
                len += 1;
            }
        }
        n_dsp
    }

    fn kwaterfill_dsp(
        &self,
        act: &[i32],
        prob: &[[f64; DSP_B]; MAX_SLOTS],
        avail: &[i32; MAX_SLOTS],
        max_ctx: i32,
        conc_dsp_n: i32,
        out: &mut [i32; MAX_SLOTS],
    ) -> f64 {
        let mut kq = [0; MAX_SLOTS];
        let mut reach = [1.0; MAX_SLOTS];
        let mut expected = [0.0; 65];
        let mut m = act.len() as i32;
        let mut e = m as f64;
        let lo = if conc_dsp_n > 0 { 0 } else { self.ks.b.kmin.clamp(0, self.k).min((self.max_rows / m - 1).max(0)) };
        for &q in act {
            let q = q as usize;
            for j in 1..=lo.min(avail[q]) as usize {
                reach[q] *= prob[q][j];
                e += reach[q];
                kq[q] += 1;
                m += 1;
            }
        }
        let dsp_draft_ms = if conc_dsp_n > 0 {
            if self.dsp_conc_dms > 0.0 { self.dsp_conc_dms } else { self.dsp_sl.draft_round * 1.10 }
        } else {
            0.0
        };
        let need_mtp_tail = conc_dsp_n < act.len() as i32;
        let mut best = -1.0;
        loop {
            expected[m as usize] = e;
            let ms = if conc_dsp_n > 0 {
                let vms = self.dsp_sl.verify_ms_ctx_wide(m, max_ctx);
                let mtp_ms = if need_mtp_tail {
                    let depth = act.iter().map(|&q| kq[q as usize].min(self.k)).max().unwrap_or(0).max(1);
                    self.draft_chain_ms(act, depth)
                } else {
                    0.0
                };
                vms + dsp_draft_ms + mtp_ms
            } else {
                let depth = act.iter().map(|&q| kq[q as usize].min(self.k)).max().unwrap_or(0).max(1);
                self.shared_verify_ms(m) + self.draft_chain_ms(act, depth)
            };
            let rate = expected[m as usize] / ms;
            if best < 0.0 || rate > best * (1.0 + self.wf_margin) {
                best = rate;
                *out = kq;
            }
            if m >= self.max_rows { break; }
            let mut pick = None;
            let mut gain = -1.0;
            for &q in act {
                let q = q as usize;
                if kq[q] < avail[q] {
                    let v = reach[q] * prob[q][kq[q] as usize + 1];
                    if v > gain { gain = v; pick = Some(q); }
                }
            }
            let Some(q) = pick else { break };
            kq[q] += 1;
            reach[q] = gain;
            e += gain;
            m += 1;
        }
        best
    }

    fn dsp_conc_observe(&mut self, n_act: i32, round_toks: i32, round_ms: f64, used_dsp: bool, allow_mtp: bool) {
        let f = 0.90;
        if used_dsp {
            self.dsp_conc_dsp_tok = self.dsp_conc_dsp_tok * f + round_toks as f64;
            self.dsp_conc_dsp_ms = self.dsp_conc_dsp_ms * f + round_ms;
        } else {
            self.dsp_conc_mtp_tok = self.dsp_conc_mtp_tok * f + round_toks as f64;
            self.dsp_conc_mtp_ms = self.dsp_conc_mtp_ms * f + round_ms;
        }
        self.dsp_conc_since += 1;
        if self.dsp_conc_probe_n > 0 {
            self.dsp_conc_probe_n -= 1;
            if self.dsp_conc_probe_n == 0 && self.dsp_conc_dsp_ms > 0.0 && self.dsp_conc_mtp_ms > 0.0 {
                let rd = self.dsp_conc_dsp_tok / self.dsp_conc_dsp_ms;
                let rm = self.dsp_conc_mtp_tok / self.dsp_conc_mtp_ms;
                self.dsp_conc_mtp = rm > rd * 1.03;
                self.dsp_conc_since = 0;
            }
            return;
        }
        if !self.dsp_conc_mtp {
            // MTP (k<=2) accepts <=2 drafts/sess + costs >= draft_round. Only probe MTP if no slot skipped MTP DRAFT (no KV hole).
            if allow_mtp && self.dsp_conc_since >= 12 && self.k > 0 {
                let mean_tok_per_sess = (round_toks as f64) / (n_act.max(1) as f64);
                let avg_dsp_tok_per_round = if self.dsp_conc_dsp_ms > 0.0 {
                    (self.dsp_conc_dsp_tok / self.dsp_conc_dsp_ms) * round_ms / (n_act.max(1) as f64)
                } else {
                    3.0
                };
                if mean_tok_per_sess < 2.8 && avg_dsp_tok_per_round < 2.9 {
                    self.dsp_conc_mtp = true;
                    self.dsp_conc_probe_n = 4;
                    self.dsp_conc_since = 0;
                }
            }
        } else if self.dsp_conc_since >= 24 {
            // Re-probe DSpine periodically while on MTP
            self.dsp_conc_mtp = false;
            self.dsp_conc_probe_n = 4;
            self.dsp_conc_since = 0;
        }
    }

    fn round_all(&mut self, act: &[i32]) -> Res<()> {
        let (cur_round, cur_active) = (self.cur_round, self.cur_active);
        self.sm.begin(MAIN, cur_round, cur_active);
        // the first decode-round MAIN of a session is DECODE1; the step takes the lowest class among its sessions
        for &q in act {
            if self.st[q as usize].rounds == 0 {
                self.sm.event = DECODE1;
                break;
            }
        }
        let mut base = [0i32; MAX_SLOTS];
        let max_ctx_act = act.iter().map(|&q| self.st[q as usize].base()).max().unwrap_or(0);
        let conc_dsp = self.dsp_on
            && self.dsp_conc_max >= 2
            && self.e.has_dsp_batch()
            && act.len() >= 2
            && act.len() <= self.dsp_conc_max as usize;
        if conc_dsp && act.len() as i32 != self.dsp_conc_last_n {
            self.dsp_conc_dsel_reset(act.len() as i32);
        }
        let wf = (self.waterfill || conc_dsp) && act.len() >= 2;
        let mtp_on = self.k > 0 && (wf || act.len() as i64 <= self.mtp_max_sess() as i64);
        let mut k = if mtp_on { self.k } else { 0 };
        if mtp_on && self.sess_drafts {
            k = k.min(sess_drafts_kv(self.k, self.max_rows, act.len() as i32));
        }
        if mtp_on {
            for &q in act {
                k = k.min(self.st[q as usize].k);
            }
        }
        let mut kq = [k; MAX_SLOTS];
        let mut aq = [-1i32; MAX_SLOTS];
        let mut nd = [0i32; MAX_SLOTS];
        let xr = mtp_on && self.ks.b.mode != 0 && self.ks.b.explore != 0 && cur_round % self.ks.b.explore as i64 == 0;
        let solo = mtp_on && self.ksolo(act.len());
        let mut pe = 0.0;
        let mut pool = [[0i32; DSP_B]; MAX_SLOTS];
        let mut prob = [[0.0f64; DSP_B]; MAX_SLOTS];
        let mut avail = [0i32; MAX_SLOTS];
        let mut ng_used = [[false; DSP_B]; MAX_SLOTS];
        let mut dsp_used = [false; MAX_SLOTS];
        let mut conc_dsp_n = 0i32;
        if wf {
            if conc_dsp {
                conc_dsp_n = self.shared_pool_dsp(act, true, &mut pool, &mut prob, &mut avail, &mut ng_used, &mut dsp_used);
                self.kwaterfill_dsp(act, &prob, &avail, max_ctx_act, conc_dsp_n, &mut kq);
            } else {
                let mut pool8 = [[0i32; DFL_B]; MAX_SLOTS];
                let mut prob8 = [[0.0f64; DFL_B]; MAX_SLOTS];
                let mut ng8 = [[false; DFL_B]; MAX_SLOTS];
                self.shared_pool(act, &mut pool8, &mut prob8, &mut avail, &mut ng8);
                self.kwaterfill(act, &prob8, &avail, &mut kq);
                for &q in act {
                    let qu = q as usize;
                    pool[qu][..DFL_B].copy_from_slice(&pool8[qu]);
                    prob[qu][..DFL_B].copy_from_slice(&prob8[qu]);
                    ng_used[qu][..DFL_B].copy_from_slice(&ng8[qu]);
                }
            }
        } else if solo {
            kq[act[0] as usize] = self.kverify(act[0], &mut pe);
        } else if mtp_on && self.ks.b.mode != 0 {
            self.kshared(act, k, xr, &mut kq);
        }
        let t0 = if self.ks.log { Some(Instant::now()) } else { None };
        let mut ms = [0.0f64; 3];
        for &q in act {
            let qu = q as usize;
            let x = &self.st[qu];
            base[qu] = x.base();
            nd[qu] = x.k;
            self.sm.open(q, if x.rounds == 0 { DECODE1 } else { ROUND });
            for r in 0..=kq[qu] {
                let tok = if r == 0 { x.tokens[base[qu] as usize] }
                    else if wf { pool[qu][r as usize] } else { x.d[r as usize] };
                self.sm.r.push(Row { sess: q, tok, pos: base[qu] + r, spos: base[qu] + r + 1, tgt: -1 });
            }
            self.sm.close();
        }
        // a session's own rows (K+1), as its solo step, so a row's bits do not depend on the batch (KStop::solo: k+1)
        self.sm.cls = row_class(if solo { kq[act[0] as usize] + 1 } else { (if mtp_on { self.k } else { 0 }) + 1 });
        self.check(&self.sm)?;
        run_step(&self.e, &self.sm, &mut self.tm)?;
        if let Some(t) = t0 {
            ms[0] = t.elapsed().as_secs_f64() * 1e3;
        }
        let mut on = Slots::new();
        let mut acc = [0i32; MAX_SLOTS];
        let mut src_row0 = [0i32; MAX_SLOTS];
        let mut bonus_tok = [0i32; MAX_SLOTS];
        let mut round_toks = 0i32;
        let m_verify = self.sm.m();
        for i in 0..self.sm.sess.len() {
            let q = self.sm.sess[i];
            let qu = q as usize;
            let r0 = self.sm.row0[i] as usize;
            src_row0[qu] = self.sm.row0[i];
            let kv = kq[qu];
            let mut a = 0;
            {
                let x = &self.st[qu];
                let so = &self.tm[r0..];
                while a < kv && (if wf { pool[qu][(a + 1) as usize] } else { x.d[(a + 1) as usize] }) == so[a as usize] {
                    a += 1;
                }
            }
            aq[qu] = a;
            round_toks += a + 1;
            bonus_tok[qu] = self.tm[r0 + a as usize];
            let (c, kept) = commit(&mut self.st[qu], &mut self.stats[qu], &self.tm[r0..r0 + (a + 1) as usize]);
            if dsp_used[qu] {
                let was_pld = self.dsp_slots[qu].pld_k > 0;
                self.dsp_slots[qu].pld_k = 0;
                self.dsp_slots[qu].pld_tier = 0;
                if was_pld {
                    let ds = &mut self.dsp_slots[qu];
                    ds.pld_rounds += 1;
                    ds.pld_drafted += kv as i64;
                    ds.pld_tokens += (a + 1) as i64;
                    ds.dsp_rounds += 1;
                    ds.dsp_drafted += kv as i64;
                    ds.dsp_tokens += (a + 1) as i64;
                } else {
                    let sl = self.dsp_slots[qu].sl;
                    let miss_pred: f64 = (1..=(a + 1).min(kv) as usize)
                        .map(|j| 1.0 - self.dsp_conc_prob(qu, j, sl[j]))
                        .sum();
                    let miss_got = if a < kv { 1.0 } else { 0.0 };
                    if self.dsp_sl.on {
                        self.dsp_sl.observe(kv, a, Some(&sl), 0.0);
                    }
                    let ds = &mut self.dsp_slots[qu];
                    ds.cal_miss_got = ds.cal_miss_got * 0.90 + miss_got;
                    ds.cal_miss_pred = ds.cal_miss_pred * 0.90 + miss_pred;
                    ds.dsp_rounds += 1;
                    ds.dsp_drafted += kv as i64;
                    ds.dsp_tokens += (a + 1) as i64;
                }
            } else {
                self.sl[qu].observe(kv, a, None, 0.0);
            }
            if self.e.has_round() {
                self.e.round(q, self.stats[qu].rounds, base[qu], a, kv)?;
            }
            let s = &mut self.stats[qu];
            s.rounds += 1;
            s.tokens += (a + 1) as i64;
            if a as usize >= s.acc.len() {
                s.acc.resize(a as usize + 1, 0);
            }
            s.acc[a as usize] += 1;
            s.drafted += kv as i64;
            if wf && ng_used[qu][1..=kv as usize].iter().any(|&v| v) {
                s.ngram_rounds += 1;
                for j in 1..=kv as usize {
                    if ng_used[qu][j] {
                        s.ngram_drafted += 1;
                        s.ngram_acc += (j <= a as usize) as i64;
                    }
                }
            }
            self.st[qu].rounds += 1;
            acc[qu] = kept.min(a); // the draft step's rows: those whose input the session committed
            let x = &self.st[qu];
            let b1 = (base[qu] + 1) as usize;
            if self.e.has_emit() && self.e.emit(q, &x.tokens[b1..b1 + c as usize], self.sm.row0[i])? {
                self.st[qu].done = true;
                continue;
            }
            if self.st[qu].force < 0 {
                on.push(q);
            }
        }
        if self.ks.log {
            self.klog(act, k, xr, &kq, &aq, &nd, &base); // the drafts' lp before the draft step replaces them
        }
        if conc_dsp {
            let used_dsp = conc_dsp_n > 0;
            let obs_dms = if self.dsp_conc_dms > 0.0 { self.dsp_conc_dms } else { self.dsp_sl.draft_round * 1.10 };
            let rms = self.dsp_sl.verify_ms_ctx_wide(m_verify, max_ctx_act)
                + if used_dsp { obs_dms } else { self.draft_chain_ms(act, self.k.max(1)) };
            let was_mtp = self.dsp_conc_mtp;
            let any_hole = on.as_slice().iter().any(|&q| self.dsp_slots[q as usize].mtp_hole);
            let allow_mtp_sw = !any_hole && !used_dsp;
            self.dsp_conc_observe(act.len() as i32, round_toks, rms, used_dsp, allow_mtp_sw);
            if !was_mtp && self.dsp_conc_mtp {
                // Switching from Concurrent DSpine to MTP: zero k so MTP primes cleanly next round
                for &q in on.as_slice() {
                    self.st[q as usize].k = 0;
                }
            }
        }
        // Batched Concurrent DSpine drafting (1 single M <= 32 forward pass for all surviving DSpine sessions)
        let mut dsp_on = Slots::new();
        let mut mtp_on_list = Slots::new();
        if conc_dsp {
            for &q in on.as_slice() {
                let qu = q as usize;
                if self.st[qu].dfl {
                    dsp_on.push(q);
                    if self.dsp_conc_mtp && !self.dsp_slots[qu].mtp_hole {
                        mtp_on_list.push(q);
                    }
                } else if !self.dsp_slots[qu].mtp_hole {
                    mtp_on_list.push(q);
                }
            }
            if !dsp_on.is_empty() {
                let cnt = dsp_on.len() as i32;
                let eff_mb = if self.dsp_conc_mb > 32 && self.dsp_conc_m48_min_s > 0 && cnt < self.dsp_conc_m48_min_s {
                    32
                } else {
                    self.dsp_conc_mb
                };
                let bs = (eff_mb / cnt).min(DSP_B as i32);
                let do_q = !self.dsp_conc_mtp;
                let mut pld_hits: [Option<(i32, [i32; DSP_B])>; DSP_BATCH_MAX] = [None; DSP_BATCH_MAX];
                let mut all_pld = do_q;
                if do_q {
                    for (j, &q) in dsp_on.as_slice().iter().enumerate() {
                        pld_hits[j] = self.dsp_pld_try(q as usize);
                        if pld_hits[j].is_none() {
                            all_pld = false;
                        }
                    }
                }
                let mut req = DspBatchReq { count: cnt, bs, query: do_q && !all_pld, phase: 0, ..DspBatchReq::default() };
                for (j, &q) in dsp_on.as_slice().iter().enumerate() {
                    let qu = q as usize;
                    req.sess[j] = q;
                    req.src_row0[j] = src_row0[qu];
                    req.rows[j] = acc[qu] + 1;
                    req.pos0[j] = base[qu];
                    req.tok0[j] = bonus_tok[qu];
                    req.lo[j] = self.dsp_slots[qu].lo;
                }
                let out = self.e.dsp_batch(&req)?;
                for (j, &q) in dsp_on.as_slice().iter().enumerate() {
                    let qu = q as usize;
                    if do_q {
                        if let Some((pk, ptok)) = pld_hits[j] {
                            let pku = (pk as usize).min(DSP_KX);
                            let ds = &mut self.dsp_slots[qu];
                            ds.sd[1..=pku].copy_from_slice(&ptok[1..=pku]);
                            for t in 1..=pku { ds.sl[t] = 0.0; }
                            ds.dsp_have = true;
                            ds.dsp_have_k = pku as i32;
                            ds.pld_k = pku as i32;
                            ds.pld_tier = 1;
                            ds.cand = CAND_DSP;
                            self.st[qu].mtp = false;
                            self.st[qu].warm = 0;
                        } else {
                            let bsu = bs as usize;
                            {
                                let ds = &mut self.dsp_slots[qu];
                                ds.sd[1..bsu].copy_from_slice(&out.tok[j][1..bsu]);
                                ds.sl[1..bsu].copy_from_slice(&out.lp[j][1..bsu]);
                                ds.dsp_have = true;
                                ds.dsp_have_k = bs - 1;
                                ds.pld_k = 0;
                                ds.pld_tier = 0;
                                ds.cand = CAND_DSP;
                            }
                            if let Some((pk, ptok)) = self.dsp_pld_val_try(qu) {
                                let pku = (pk as usize).min(DSP_KX);
                                let ds = &mut self.dsp_slots[qu];
                                ds.sd[1..=pku].copy_from_slice(&ptok[1..=pku]);
                                for t in 2..=pku { ds.sl[t] = -0.05; }
                                ds.dsp_have_k = pku as i32;
                                ds.pld_k = pku as i32;
                                ds.pld_tier = 2;
                            }
                            self.st[qu].mtp = false;
                            self.st[qu].warm = 0;
                        }
                    } else {
                        let ds = &mut self.dsp_slots[qu];
                        ds.dsp_have = false;
                        ds.dsp_have_k = 0;
                        ds.pld_k = 0;
                        ds.pld_tier = 0;
                    }
                }
            }
        } else {
            for &q in on.as_slice() {
                if !(self.dsp_on && self.dsp_slots[q as usize].mtp_hole) {
                    mtp_on_list.push(q);
                }
            }
        }
        // Any active DSpine session whose MTP DRAFT is skipped on this concurrent round records an MTP KV hole
        // so later transitions (conc -> solo, demote, forced) never invoke MTP DRAFT past PrefixReuse::draft_end.
        if conc_dsp && !self.dsp_conc_mtp && self.k > 0 {
            for &q in self.sm.sess.iter() {
                let qu = q as usize;
                if !self.st[qu].done && self.st[qu].dfl {
                    self.dsp_slots[qu].mtp_hole = true;
                    self.st[qu].k = 0;
                }
            }
        }
        let t1 = if self.ks.log { Some(Instant::now()) } else { None };
        let mut dm = 0;
        let skip_mtp_all = (conc_dsp && !self.dsp_conc_mtp && mtp_on_list.is_empty())
            || (self.dsp_on && self.sm.sess.iter().all(|&q| self.st[q as usize].done || self.dsp_slots[q as usize].mtp_hole));
        let ndraft = if skip_mtp_all {
            0
        } else {
            self.sm.sess.iter().filter(|&&q| {
                let qu = q as usize;
                !self.st[qu].done
                    && !(self.dsp_on && self.dsp_slots[qu].mtp_hole)
                    && (!conc_dsp || self.dsp_conc_mtp || !self.st[qu].dfl)
            }).count() as i64
        };
        let mms = self.mtp_max_sess() as i64;
        let draft_on = !skip_mtp_all && self.k > 0 && ndraft > 0 && (wf || (ndraft <= mms && mtp_on_list.len() as i64 <= mms));
        if draft_on {
            // first-form draft: one step, rows a+1 of each MTP survivor
            self.sd.begin(DRAFT, cur_round, cur_active).event = self.sm.event;
            for i in 0..self.sm.sess.len() {
                let q = self.sm.sess[i];
                let qu = q as usize;
                let x = &self.st[qu];
                if x.done || (self.dsp_on && self.dsp_slots[qu].mtp_hole) || (conc_dsp && !self.dsp_conc_mtp && x.dfl) {
                    continue;
                }
                let b1 = (base[qu] + 1) as usize;
                self.sd.draft_rows(q, self.sm.ev[i], base[qu], &x.tokens, b1, (acc[qu] + 1) as usize);
            }
            if !self.sd.sess.is_empty() {
                self.sd.cls = row_class(self.sd.m());
                self.check(&self.sd)?;
                dm = self.sd.m();
                run_step(&self.e, &self.sd, &mut self.td)?;
                for i in 0..self.sd.sess.len() {
                    // dlm[1]: KStop's input once GR8_DFL_REUSE=2 promotes the session to the solo path
                    let row = self.sd.row0[i] + self.sd.rows[i] - 1;
                    let lp = self.dlp(self.sd.sess[i] as usize, 1, row)?;
                    let x = &mut self.st[self.sd.sess[i] as usize];
                    x.d[1] = self.td[row as usize];
                    x.dlm[1] = lp;
                }
            }
        }
        if draft_on && !mtp_on_list.is_empty() {
            // the chain carries each survivor's own round class
            let mut evs = [0i32; MAX_SLOTS];
            for (j, &q) in mtp_on_list.as_slice().iter().enumerate() {
                evs[j] = match self.sm.sess.iter().position(|&s| s == q) {
                    Some(i) => self.sm.ev[i],
                    None => self.sm.event,
                };
            }
            let t2 = if self.ks.log { Some(Instant::now()) } else { None };
            let kc = if solo && mtp_on_list.len() == 1 { 0 }
                else if wf { self.shared_chain_depth(mtp_on_list.as_slice()) }
                else { self.choose(mtp_on_list.as_slice()) };
            if solo && mtp_on_list.len() == 1 {
                self.kchain(mtp_on_list.v[0], evs[0])?;
            } else {
                self.chain(mtp_on_list.as_slice(), &evs[..mtp_on_list.len()], kc, 1)?;
            }
            if let (Some(t0), Some(t1), Some(t2)) = (t0, t1, t2) {
                let t3 = Instant::now();
                ms[1] = (t2 - t1).as_secs_f64() * 1e3;
                ms[2] = (t3 - t2).as_secs_f64() * 1e3;
                let nch = if mtp_on_list.is_empty() {
                    0
                } else {
                    (if solo && mtp_on_list.len() == 1 { self.st[mtp_on_list.v[0] as usize].k } else { kc }) - 1
                };
                let mut l = String::new();
                cfmt!(
                    l,
                    "# kstopb_ms round %ld main %.3f draft %.3f dM %d chain %.3f nch %d cM %d round %.3f\n",
                    cur_round,
                    ms[0],
                    ms[1],
                    dm,
                    ms[2],
                    nch,
                    mtp_on_list.len() as i32,
                    (t3 - t0).as_secs_f64() * 1e3
                );
                stderr_line(&l);
            }
        } else {
            for &q in on.as_slice() {
                if !conc_dsp || self.dsp_conc_mtp || !self.st[q as usize].dfl {
                    self.st[q as usize].k = 0;
                }
            }
        }
        Ok(())
    }

    /// The head supplies a conditional, not kprob's cumulative product. Blend only observed
    /// evidence, conservatively: unobserved positions retain their head confidence.
    fn shared_prob(&self, q: usize, j: usize, lp: f32) -> f64 {
        let sl = &self.sl[q];
        let p = if lp.is_nan() { sl.rate(j) } else { (lp as f64).exp().clamp(0.0, 1.0) };
        if sl.pn[j] > 0.0 {
            p.min((sl.pk[j] + sl.prior * p) / (sl.pn[j] + sl.prior)).clamp(0.0, 1.0)
        } else { p.clamp(0.0, 1.0) }
    }

    /// Build a coherent prefix. An n-gram may replace a weaker head proposal or extend its
    /// tail. Once it diverges, later MTP tokens no longer have this prefix and are unavailable.
    fn shared_pool(&self, act: &[i32], tok: &mut [[i32; DFL_B]; MAX_SLOTS],
                   prob: &mut [[f64; DFL_B]; MAX_SLOTS], avail: &mut [i32; MAX_SLOTS],
                   ng_used: &mut [[bool; DFL_B]; MAX_SLOTS]) {
        for &q in act {
            let q = q as usize;
            let x = &self.st[q];
            let mtp = x.k.min(self.k).clamp(0, 7) as usize;
            let cap = if self.ng.t.is_some() { self.ng.kmax.max(mtp as i32).min(7) as usize } else { mtp };
            let cap = cap.min((self.max_rows - act.len() as i32).max(0) as usize);
            let mut ctx = [0; crate::ngram::NMAX + DFL_B];
            let start = x.tokens.len().saturating_sub(crate::ngram::NMAX);
            let mut len = x.tokens.len() - start;
            ctx[..len].copy_from_slice(&x.tokens[start..]);
            let mut same = true;
            for j in 1..=cap {
                let mp = if same && j <= mtp { Some((x.d[j], self.shared_prob(q, j, self.wf_lp[q][j]))) } else { None };
                let np = self.ng.t.as_ref().and_then(|t| {
                    if j > self.ng.kmax as usize { return None; }
                    t.next(&ctx[..len]).map(|(v, p)| (v, t.conf(p).clamp(0.0, 1.0)))
                });
                let (v, p, ng) = match (mp, np) {
                    (Some((_, p)), Some((n, c))) if c > p => (n, c, true),
                    (Some((v, p)), _) => (v, p, false),
                    (None, Some((n, c))) => (n, c, true),
                    (None, None) => break,
                };
                tok[q][j] = v;
                prob[q][j] = p;
                ng_used[q][j] = ng;
                same = same && j <= mtp && v == x.d[j];
                ctx[len] = v;
                len += 1;
                avail[q] = j as i32;
            }
        }
    }

    fn shared_verify_ms(&self, m: i32) -> f64 { self.cost.main0 + self.cost.main_row * m as f64 }

    fn draft_chain_ms(&self, act: &[i32], k: i32) -> f64 {
        if self.k == 0 { return 0.0; }
        self.cost.draft0 + self.cost.draft_sess * act.len() as f64
            + (k - 1).max(0) as f64 * (self.cost.chain0 + self.cost.chain_sess * act.len() as f64)
    }

    /// Enumerate the greedy prefix frontier with fixed storage. Every width is boot-captured.
    /// Strict comparisons retain the earlier act entry on ties and the smaller width on plateaus.
    fn kwaterfill(&self, act: &[i32], prob: &[[f64; DFL_B]; MAX_SLOTS], avail: &[i32; MAX_SLOTS],
                  out: &mut [i32; MAX_SLOTS]) -> f64 {
        let mut kq = [0; MAX_SLOTS];
        let mut reach = [1.0; MAX_SLOTS];
        let mut expected = [0.0; 65];
        let mut m = act.len() as i32;
        let mut e = m as f64;
        // Feasibility takes precedence when a session has no drafts or the configured floor cannot fit.
        let lo = self.ks.b.kmin.clamp(0, self.k).min((self.max_rows / m - 1).max(0));
        for &q in act {
            let q = q as usize;
            for j in 1..=lo.min(avail[q]) as usize {
                reach[q] *= prob[q][j];
                e += reach[q];
                kq[q] += 1;
                m += 1;
            }
        }
        let mut best = -1.0;
        loop {
            expected[m as usize] = e;
            let depth = act.iter().map(|&q| kq[q as usize].min(self.k)).max().unwrap_or(0).max(1);
            let ms = self.shared_verify_ms(m) + self.draft_chain_ms(act, depth);
            let rate = expected[m as usize] / ms;
            if best < 0.0 || rate > best * (1.0 + self.wf_margin) {
                best = rate;
                *out = kq;
            }
            if m >= self.max_rows { break; }
            let mut pick = None;
            let mut gain = -1.0;
            for &q in act {
                let q = q as usize;
                if kq[q] < avail[q] {
                    let v = reach[q] * prob[q][kq[q] as usize + 1];
                    if v > gain { gain = v; pick = Some(q); }
                }
            }
            let Some(q) = pick else { break };
            kq[q] += 1;
            reach[q] = gain;
            e += gain;
            m += 1;
        }
        best
    }

    /// Reprice the next chain from the new first draft and observed deeper survival. Unlike
    /// reusing this round's depth this can recover after a short/empty available draft pool.
    /// Only the first new draft exists; its confidence seeds every depth, blended with that depth's observed survival.
    fn shared_chain_depth(&self, act: &[i32]) -> i32 {
        if act.is_empty() { return 0; }
        let mut prob = [[0.0; DFL_B]; MAX_SLOTS];
        let mut avail = [0; MAX_SLOTS];
        for &q in act {
            let q = q as usize;
            avail[q] = self.k;
            for j in 1..=self.k as usize {
                prob[q][j] = self.shared_prob(q, j, self.wf_lp[q][1]);
            }
        }
        let mut kq = [0; MAX_SLOTS];
        self.kwaterfill(act, &prob, &avail, &mut kq);
        act.iter().map(|&q| kq[q as usize]).max().unwrap_or(1).max(1)
    }

    /// KStopB: each session's verified drafts kq[q] <= k in a shared round (rank-invariant: the drafts'
    /// log-probabilities, the round's sessions and its id)
    fn kshared(&self, act: &[i32], k: i32, xr: bool, kq: &mut [i32; MAX_SLOTS]) {
        let s = act.len() as i32;
        let lo = self.ks.b.kmin.min(k);
        let mut m = 0;
        for &q in act {
            let mut j = 0;
            if xr {
                let h = (self.cur_round as u64)
                    .wrapping_mul(0x9E3779B97F4A7C15)
                    .wrapping_add((q as u64).wrapping_mul(0xBF58476D1CE4E5B9));
                j = lo + ((h >> 33) as i32) % (k - lo + 1);
            } else {
                while j < k && kprob(&self.st[q as usize], j + 1) >= self.ks.b.tau[s as usize][(j + 1) as usize] {
                    j += 1;
                }
            }
            kq[q as usize] = j.max(lo);
            m += kq[q as usize] + 1;
        }
        while m != s * (k + 1) && !self.ks.b.width(s, self.k, m) {
            // a width the boot did not capture: the unverified draft most likely right joins (ties: the first in act)
            let (mut bq, mut bp) = (-1i32, -1.0f64);
            for &q in act {
                if kq[q as usize] < k {
                    let p = kprob(&self.st[q as usize], kq[q as usize] + 1);
                    if p > bp {
                        bp = p;
                        bq = q;
                    }
                }
            }
            kq[bq as usize] += 1;
            m += 1;
        }
    }

    /// GR8_MTP_LPLOG: one "# kstopb" line per shared round, after its verify
    #[allow(clippy::too_many_arguments)]
    fn klog(
        &self,
        act: &[i32],
        k: i32,
        xr: bool,
        kq: &[i32; MAX_SLOTS],
        aq: &[i32; MAX_SLOTS],
        nd: &[i32; MAX_SLOTS],
        base: &[i32; MAX_SLOTS],
    ) {
        let mut l = String::new();
        let mut hs: u32 = 0;
        for &q in act {
            let qu = q as usize;
            let x = &self.st[qu];
            cfmt!(l, " %d:%d:%d:%d:", q, kq[qu], aq[qu], nd[qu]);
            for j in 1..=nd[qu].max(0) as usize {
                let sep = cstr(if j > 1 { "," } else { "" });
                cfmt!(l, "%s%.6g", sep.as_ptr(), x.dlm[j] as f64);
            }
            cfmt!(l, "@%d", base[qu]);
            hs = hs.wrapping_mul(0x01000193) ^ SpecLen::hash(Some(&x.dlm), nd[qu], kq[qu]);
        }
        let ls = cstr(&l);
        let mut o = String::new();
        cfmt!(
            o,
            "# kstopb round %ld S %zu M %d k %d x %d sess%s hash %08x\n",
            self.cur_round,
            act.len(),
            self.sm.m(),
            k,
            xr as i32,
            ls.as_ptr(),
            hs
        );
        stderr_line(&o);
    }

    /// one round of solo DFlash2 session q (dflash.cuh dflash_sequence's round): verify k + 1 rows, accept, emit. Then
    /// the MTP first-form pass and the drafter step run over the a + 1 accepted rows. On MTP (x.mtp) the round verifies the
    /// MTP drafts, the drafter step takes the rows as context only, and the chain steps follow.
    fn round_dfl(&mut self, q: i32) -> Res<()> {
        let qu = q as usize;
        let (cur_round, cur_active) = (self.cur_round, self.cur_active);
        let base = self.st[qu].base();
        let m = self.st[qu].mtp;
        let mut pe = 0.0;
        let mut k = if m {
            if self.ks.mode != 0 {
                self.kverify(q, &mut pe)
            } else {
                self.st[qu].k
            }
        } else if self.dsl.on {
            self.dsl.choose(Some(&self.st[qu].dl), self.dkv, self.dkv, Some(&mut pe))
        } else {
            self.dkv
        };
        // GR8_DFL_VERIFY_CAP: lossless confidence survival cap on solo DFlash2 rounds (K* in 0..=k).
        // Every rank evaluates identical f64 exp() products on bit-identical st[qu].dl -> zero fabric divergence.
        if !m && self.dfl_verify_cap > 0.0 {
            let mut surv = 1.0_f64;
            let mut cap_k = 0_i32;
            let dl = &self.st[qu].dl;
            for j in 1..=k.max(0) as usize {
                let lp = dl[j];
                if !lp.is_finite() {
                    break;
                }
                surv *= (lp as f64).exp();
                if surv < self.dfl_verify_cap {
                    break;
                }
                cap_k = j as i32;
            }
            if cap_k < k {
                k = cap_k;
                if self.dsl.on {
                    self.dsl.ratio(k, Some(&self.st[qu].dl), self.dkv, Some(&mut pe));
                }
            }
        }
        // the drafts this round verifies: MTP's, DFlash2's, or the n-gram table's chain (GR8_NGRAM)
        let mut dr = [0i32; 16];
        {
            let x = &self.st[qu];
            let src: &[i32] = if m { &x.d } else { &x.dd };
            let n = src.len().min(dr.len());
            dr[..n].copy_from_slice(&src[..n]);
        }
        let mut nd = [0i32; DFL_B];
        let (mut ne, mut de) = (0.0, 0.0);
        let nk = if self.ng.t.is_some() { self.ngram_pick(q, base, m, k, &mut nd, &mut ne, &mut de) } else { 0 };
        let kd = k;
        if nk != 0 {
            dr[..DFL_B].copy_from_slice(&nd);
            k = nk;
        }
        k = k.clamp(0, (dr.len() - 1) as i32);
        let ev = if self.st[qu].rounds == 0 { DECODE1 } else { ROUND };
        self.sm.begin(MAIN, cur_round, cur_active).event = ev;
        {
            let x = &self.st[qu];
            self.sm.open(q, ev);
            for r in 0..=k {
                let tok = if r > 0 { dr[r as usize] } else { x.tokens[base as usize] };
                self.sm.r.push(Row { sess: q, tok, pos: base + r, spos: base + r + 1, tgt: -1 });
            }
            self.sm.close();
        }
        self.sm.cls = row_class(if m && self.ks.mode == 0 && nk == 0 { self.k + 1 } else { k + 1 });
        self.check(&self.sm)?;
        run_step(&self.e, &self.sm, &mut self.tm)?;
        let mut a = 0;
        while a < k && dr[(a + 1) as usize] == self.tm[a as usize] {
            a += 1;
        }
        let (c, kept) = commit(&mut self.st[qu], &mut self.stats[qu], &self.tm[..(a + 1) as usize]);
        if nk == 0 && !m && self.dsl.on {
            self.dsl.observe(k, a, Some(&self.st[qu].dl), pe);
        }
        if nk == 0 && self.sel.on {
            self.score(q, k, a, pe);
        }
        if nk == 0 && self.ng.t.is_some() {
            let lp = ng_lp(&self.st[qu], m, self.ks.mode);
            if m {
                self.ngm.observe(k, a, lp, 0.0);
            } else {
                self.ngd.observe(k, a, lp, 0.0);
            }
        }
        if nk != 0 {
            self.ngram_score(q, m, kd, a, de);
            let s = &mut self.stats[qu];
            s.ngram_rounds += 1;
            s.ngram_drafted += k as i64;
            s.ngram_acc += a as i64;
            if self.ng.log {
                // hash: the chain's tokens and its length, then the drafter's log-probabilities (the decision's inputs)
                let mut tk = [0f32; DFL_B];
                for j in 1..=k as usize {
                    tk[j] = dr[j] as f32;
                }
                let lp = ng_lp(&self.st[qu], m, self.ks.mode);
                let h = SpecLen::hash(Some(&tk), k, k) ^ lp.map_or(0, |l| SpecLen::hash(Some(l), kd, kd));
                let dname = cstr(if m { "mtp" } else { "dfl" });
                let mut l = String::new();
                cfmt!(
                    l,
                    "# ngram round %ld slot %d base %d k %d a %d expected %.3f drafter %s k %d expected %.3f hash %08x\n",
                    cur_round,
                    q,
                    base,
                    k,
                    a,
                    ne,
                    dname.as_ptr(),
                    kd,
                    de,
                    h
                );
                stderr_line(&l);
            }
        }
        if self.ks.log && nk == 0 {
            // GR8_MTP_LPLOG: the verified drafts' log-probabilities (MTP: every drafted one), and MTP's d[1] with
            // whether the target took it (t[0])
            let x = &self.st[qu];
            let n = if m { x.k } else { k };
            let lp: &[f32] = if m { &x.dlm } else { &x.dl };
            let mut ls = String::new();
            for (j, &v) in lp.iter().enumerate().take(n.max(0) as usize + 1).skip(1) {
                let sep = cstr(if j > 1 { "," } else { "" });
                cfmt!(ls, "%s%.6g", sep.as_ptr(), v as f64);
            }
            let (lsc, dname) = (cstr(&ls), cstr(if m { "mtp" } else { "dfl" }));
            let mut l = String::new();
            cfmt!(
                l,
                "# kstop round %ld slot %d n %ld %s base %d k %d nd %d a %d lp %s m1 %.6g m1ok %d pe %.3f hash %08x\n",
                cur_round,
                q,
                self.stats[qu].rounds,
                dname.as_ptr(),
                base,
                k,
                n,
                a,
                lsc.as_ptr(),
                x.dlm[1] as f64,
                (x.d[1] == self.tm[0]) as i32,
                pe,
                SpecLen::hash(Some(lp), n, k)
            );
            stderr_line(&l);
        }
        if self.e.has_round() {
            self.e.round(q, self.stats[qu].rounds, base, a, k)?;
        }
        {
            let s = &mut self.stats[qu];
            s.rounds += 1;
            s.tokens += (a + 1) as i64;
            s.acc[a as usize] += 1;
            s.drafted += k as i64;
            if nk != 0 {
            } else if m {
                s.mtp_rounds += 1;
            } else {
                s.dfl_rounds += 1;
            }
        }
        self.st[qu].rounds += 1;
        {
            let x = &self.st[qu];
            let b1 = (base + 1) as usize;
            if self.e.has_emit() && self.e.emit(q, &x.tokens[b1..b1 + c as usize], 0)? {
                self.st[qu].done = true;
                return Ok(());
            }
        }
        // GR8_DRAFT_PAR: the drafter choice reads nothing the first form writes, so it is made first and the drafter
        // step runs under the first form
        let par = self.par && self.st[qu].force < 0;
        let (mut nm, mut probe) = (false, false);
        let tok_a = self.tm[a as usize];
        let mut r = DflReq::default();
        if par {
            r = self.choose_drafter(q, base, a, tok_a, &mut nm, &mut probe);
            r.phase = 1;
            self.drafts(q, &r)?;
        }
        let dn = kept.min(a) + 1; // rows whose input the session committed
        self.sd.begin(DRAFT, cur_round, cur_active).event = ev;
        {
            let x = &self.st[qu];
            let b1 = (base + 1) as usize;
            self.sd.draft_rows(q, ev, base, &x.tokens, b1, dn as usize);
        }
        self.sd.cls = row_class(self.sd.m());
        self.check(&self.sd)?;
        run_step(&self.e, &self.sd, &mut self.td)?;
        self.st[qu].d[1] = self.td[(dn - 1) as usize];
        let lp = self.dlp(qu, 1, dn - 1)?;
        self.st[qu].dlm[1] = lp;
        if self.st[qu].force >= 0 {
            // the insert cut this round: the drafter takes the rows as context, forced() drafts
            let lo = self.st[qu].lo;
            self.drafts(q, &DflReq { sess: q, rows: dn, pos0: base, tok0: 0, lo, query: false, phase: 0 })?;
            self.st[qu].pb = -1;
            return Ok(());
        }
        if !par {
            r = self.choose_drafter(q, base, a, tok_a, &mut nm, &mut probe);
            self.drafts(q, &r)?;
        } else {
            // the chain needs only d[1]: it runs before the wait, under the drafter step too
            if nm {
                self.kchain(q, ev)?;
            }
            r.phase = 2;
            self.drafts(q, &r)?;
        }
        let x = &mut self.st[qu];
        if probe {
            x.pb = base + a + 1;
            x.pd = x.dd;
            x.pl = x.dl;
        }
        if !nm {
            x.pb = -1;
        }
        if nm && !par {
            self.kchain(q, ev)?;
        }
        Ok(())
    }

    /// the drafter of the next round (drafter choice, GR8_DFL_REUSE warm-up) and this round's drafter step: the a + 1
    /// committed rows as context, drafting when the next round is on DFlash2 or probes
    fn choose_drafter(&mut self, q: i32, base: i32, a: i32, tok: i32, nm: &mut bool, probe: &mut bool) -> DflReq {
        let qu = q as usize;
        *nm = self.sel.on && self.next_mtp(qu);
        if self.ks.log && self.sel.on && self.sel.model != 0 {
            // GR8_MTP_LPLOG with DSel::model: the tokens per ms the choice compares after this round, and its MTP means
            let (rm, rd) = self.dsel_rates();
            let s = &self.sel;
            let next = cstr(if *nm { "mtp" } else { "dfl" });
            let mut l = String::new();
            cfmt!(
                l,
                "# dsel round %ld slot %d rm %.6f rd %.6f c1 %.4f mtp_rounds %.3f ms %.3f g %.4f next %s\n",
                self.cur_round,
                q,
                rm,
                rd,
                s.m.rate(1),
                s.rn,
                if s.rn > 0.0 { s.rc / s.rn } else { 0.0 },
                if s.an > 0.0 { s.ag / s.an } else { 0.0 },
                next.as_ptr()
            );
            stderr_line(&l);
        }
        let x = &mut self.st[qu];
        if x.warm != 0 {
            // GR8_DFL_REUSE warm-up: DFlash2 once it is over
            *nm = base + a + 1 < x.warm;
            if !*nm {
                x.warm = 0;
            }
        }
        if *nm != x.mtp {
            x.since = 0;
            self.stats[qu].switches += 1;
        }
        x.since += 1;
        x.mtp = *nm;
        *probe = *nm && x.warm == 0 && x.pb < 0 && {
            x.mn += 1;
            x.mn % self.sel.probe == 0
        };
        DflReq { sess: q, rows: a + 1, pos0: base, tok0: tok, lo: x.lo, query: !*nm || *probe, phase: 0 }
    }

    fn drafts(&mut self, q: i32, r: &DflReq) -> Res<()> {
        let o = self.e.dfl(r)?;
        if self.reuse.mode != 0 && r.phase != 2 {
            self.ring_rows(q, r);
        }
        if !r.query || r.phase == 1 {
            return Ok(());
        }
        let x = &mut self.st[q as usize];
        x.dd[1..DFL_B].copy_from_slice(&o.tok[1..DFL_B]);
        x.dl[1..DFL_B].copy_from_slice(&o.lp[1..DFL_B]);
        Ok(())
    }

    fn ring_rows(&mut self, q: i32, r: &DflReq) {
        if self.ring.q != q {
            self.ring.set(q, r.pos0, r.pos0, r.pos0 - 1);
        }
        if r.pos0 > self.ring.end {
            self.ring.lo = r.pos0; // a gap: the rows below are not this context's
        }
        self.ring.end = r.pos0 + r.rows;
        self.ring.top = self.ring.top.max(self.ring.end - 1 + if r.query { DFL_B as i32 } else { 0 });
    }

    /// GR8_NGRAM: the table's chain after tokens[0..=base] when it promises more tokens per verify ms than the
    /// drafter's k drafts: its length (0: the drafter's), the chain in nd[1..], the expected tokens of both
    #[allow(clippy::too_many_arguments)]
    fn ngram_pick(&self, q: i32, base: i32, m: bool, k: i32, nd: &mut [i32; DFL_B], ne: &mut f64, de: &mut f64) -> i32 {
        // Some runtimes only enabled the table for shared rounds; keep their solo behavior.
        if self.waterfill && self.wf_ng_shared_only { return 0; }
        let x = &self.st[q as usize];
        let Some(t) = &self.ng.t else { return 0 };
        let mut c = [0.0f64; DFL_B];
        let n = t.chain(&x.tokens[..(base + 1) as usize], self.ng.kmax as usize, nd, &mut c) as i32;
        if n < self.ng.kmin {
            return 0;
        }
        let (mut bk, mut e, mut s, mut br) = (0, 1.0, 1.0, -1.0);
        for j in 1..=n {
            s *= c[j as usize];
            e += s;
            let r = e / self.dsl.verify_ms(j + 1);
            if j >= self.ng.kmin && r > br * (1.0 + 1e-9) {
                br = r;
                bk = j;
                *ne = e;
            }
        }
        let mut ed = 0.0;
        let est = if m { &self.ngm } else { &self.ngd };
        est.ratio(k, ng_lp(x, m, self.ks.mode), k, Some(&mut ed));
        *de = ed;
        if br > ed / self.dsl.verify_ms(k + 1) * (1.0 + self.ng.margin) {
            bk
        } else {
            0
        }
    }

    /// GR8_NGRAM: a round that verified the table's chain still teaches the drafter's estimates: its kd drafts against
    /// the a + 1 target tokens the verify produced (tm)
    fn ngram_score(&mut self, q: i32, m: bool, kd: i32, a: i32, de: f64) {
        let qu = q as usize;
        let x = &self.st[qu];
        let t = &self.tm;
        let dr: &[i32] = if m { &x.d } else { &x.dd };
        let lp = ng_lp(x, m, self.ks.mode);
        let mut b = 0;
        while b < kd && b < a + 1 && dr[(b + 1) as usize] == t[b as usize] {
            b += 1;
        }
        let ko = if b == a + 1 { b } else { (b + 1).min(kd) }; // known right ones, and the first miss
        if ko == 0 {
            return;
        }
        if m {
            self.ngm.observe(ko, b, lp, 0.0);
        } else {
            self.ngd.observe(ko, b, lp, 0.0);
        }
        if m {
            // as score() on an MTP round, with what the verify showed of MTP's drafts
            if self.sel.on || self.ks.mode == 2 {
                self.sel.m.observe(ko, b, lp, de);
            }
            if self.sel.on {
                self.probe_score(qu);
            }
            return;
        }
        if self.dsl.on {
            self.dsl.observe(ko, b, lp, de);
        }
        if self.sel.on {
            // as score() on a DFlash2 round: MTP's first draft (t[0] is always known) and DFlash2's drafts
            self.sel.d.observe(ko, b, lp, 0.0);
            let ml = if self.ks.mode != 0 { Some(&x.dlm[..]) } else { None };
            self.sel.m.observe(1, (x.d[1] == t[0]) as i32, ml, 0.0);
            self.dfl_obs(b.min(kd) + 1, kd);
        }
    }

    /// the chain of a solo session about to verify MTP drafts: K-1 steps, or with KStop while kmore() allows
    fn kchain(&mut self, q: i32, ev: i32) -> Res<()> {
        if self.ks.mode == 0 {
            return self.chain(&[q], &[ev], self.k, 1);
        }
        let mut n = 1;
        while n < self.kmax() && self.kmore(q, n) {
            self.chain(&[q], &[ev], n + 1, n)?;
            n += 1;
        }
        self.st[q as usize].k = n;
        Ok(())
    }
    fn kmax(&self) -> i32 {
        if self.ks.kmax != 0 {
            self.ks.kmax
        } else {
            self.k
        }
    }
    /// KStop::solo: a round_all of n sessions is a solo MTP-only round (mode 1)
    fn ksolo(&self, n: usize) -> bool {
        self.ks.solo && self.ks.mode == 1 && n == 1
    }
    /// KStop::solo, before a round of several sessions: a session whose chain stopped short drafts up to K
    fn complete(&mut self, act: &[i32]) -> Res<()> {
        for &q in act {
            let x = &self.st[q as usize];
            if x.k < self.k && x.force < 0 {
                let j0 = x.k;
                self.chain(&[q], &[ROUND], self.k, j0)?;
            }
        }
        Ok(())
    }
    /// KStop: one more chain step after n drafts (mode 1: draft n + 1 could still pass, and drafts 1..n do)
    fn kmore(&self, q: i32, n: i32) -> bool {
        let x = &self.st[q as usize];
        if self.ks.mode == 2 {
            return self.sel.m.more(&x.dlm, n);
        }
        for j in 1..=n {
            if kprob(x, j) < self.ks.tau[j as usize] {
                return false;
            }
        }
        kprob(x, n) >= self.ks.tau[(n + 1) as usize]
    }
    /// KStop: the drafts of x.d[1..x.k] to verify (at least one, at most kmax)
    fn kverify(&self, q: i32, pe: &mut f64) -> i32 {
        let x = &self.st[q as usize];
        let n = x.k.min(self.kmax());
        if self.ks.mode == 2 {
            return self.sel.m.choose(Some(&x.dlm), n, n, Some(pe));
        }
        let mut k = 0;
        while k < n && kprob(x, k + 1) >= self.ks.tau[(k + 1) as usize] {
            k += 1;
        }
        k.max(1)
    }
    fn dlp(&mut self, q: usize, j: usize, row: i32) -> Res<f32> {
        let legacy = self.ks.mode != 0 || self.ks.b.mode != 0 || self.ks.log;
        let lp = if self.e.has_lp() && (legacy || self.waterfill) { self.e.lp(row)? } else { f32::NAN };
        if self.waterfill { self.wf_lp[q][j] = lp; }
        // Extra confidence reads must not change the solo policies' inputs.
        Ok(if legacy && !(self.waterfill && self.wf_ng_shared_only) { lp } else { f32::NAN })
    }

    /// GR8_DFL_REUSE, a DFlash2 session's start: the drafter's context starts at the lowest position the ring still
    /// holds for this prompt. With fewer than reuse.min rows the session drafts with MTP until the drafter holds that
    /// many
    fn reuse_start(&mut self, q: i32) {
        let qu = q as usize;
        let (n, from) = (self.st[qu].n, self.st[qu].lo);
        let wlo = (n - 1 - DFL_WIN).max(0);
        if from > wlo {
            let t: &[i32] = if self.ring.q >= 0 { &self.st[self.ring.q as usize].tokens } else { &self.ring.tok };
            let a = wlo.max(self.ring.lo).max(self.ring.top - DFL_RING + 1);
            let xt = &self.st[qu].tokens;
            let fu = from as usize;
            if a < from && self.ring.end >= from && t.len() >= fu && xt.len() >= fu && t[..fu] == xt[..fu] {
                self.st[qu].lo = a;
            }
        }
        let lo = self.st[qu].lo;
        if self.dsp_on {
            self.dsp_slots[qu].lo = lo;
        }
        self.ring.set(q, lo, n - 1, n - 2);
        let x = &mut self.st[qu];
        if self.reuse.min != 0 && x.lo > 0 && n - x.lo < self.reuse.min {
            x.warm = x.lo + self.reuse.min;
            x.mtp = true;
        }
        let s = &mut self.stats[qu];
        s.dfl_from = from;
        s.dfl_lo = x.lo;
        s.dfl_warm = x.warm;
    }

    /// drafter choice: teach the estimates what this round's tokens tm[0..=a] say about each drafter
    fn score(&mut self, q: i32, k: i32, a: i32, pe: f64) {
        let qu = q as usize;
        let x = &self.st[qu];
        let ml = if self.ks.mode != 0 { Some(&x.dlm[..]) } else { None }; // KStop: MTP's confidence buckets
        if !x.mtp {
            self.sel.d.observe(k, a, Some(&x.dl), 0.0);
            self.sel.m.observe(1, (x.d[1] == self.tm[0]) as i32, ml, 0.0);
            self.dfl_obs(a + 1, k);
            return;
        }
        self.sel.m.observe(k, a, ml, pe);
        if self.sel.model != 0 {
            // the round as drafted (x.k) and verified (k), at the table's cost: each rank's clock differs
            let f = self.sel.m.pos_decay;
            let cost = self.mtp_cost_ctx(k, x.k, x.base());
            let s = &mut self.sel;
            s.rn = s.rn * f + 1.0;
            s.rc = s.rc * f + cost;
            s.an *= f;
            s.ag *= f;
            if a >= 1 {
                s.an += 1.0;
                s.ag += (a - 1) as f64;
            }
            s.dn *= s.tab.r;
            s.dt *= s.tab.r;
            s.dc *= s.tab.r;
        }
        self.probe_score(qu);
    }

    /// tab.r: a DFlash2 round (or a scored probe) that committed c tokens verifying k drafts, at the table's cost
    fn dfl_obs(&mut self, c: i32, k: i32) {
        let s = &mut self.sel;
        if s.model == 0 || s.tab.r.is_nan() || s.tab.r <= 0.0 {
            return;
        }
        let f = s.d.pos_decay;
        s.dn = s.dn * f + 1.0;
        s.dt = s.dt * f + c as f64;
        s.dc = s.dc * f + s.tab.verify((k + 1) as f64) + s.tab.d;
    }

    /// a probe's drafts pd[j] are for positions pb + j. It scores them once a mismatch or all DFL_B - 1 are committed
    fn probe_score(&mut self, qu: usize) {
        let x = &self.st[qu];
        if x.pb < 0 {
            return;
        }
        let have = x.tokens.len() as i32 - 1 - x.pb;
        let n = DFL_B as i32 - 1;
        let mut b = 0;
        while b < n && b < have && x.pd[(b + 1) as usize] == x.tokens[(x.pb + b + 1) as usize] {
            b += 1;
        }
        if b < n && b == have {
            return; // every committed position matched so far: wait for more
        }
        let pl = x.pl;
        self.sel.d.observe((b + 1).min(n), b, Some(&pl), 0.0);
        let dkv = self.dkv;
        let k_opt = if self.dsp_on && self.dsl.on {
            self.dsl.choose(Some(&pl), dkv, dkv, None)
        } else {
            dkv
        };
        self.dfl_obs(b.min(k_opt) + 1, k_opt); // as a round verifying k_opt drafts would have
        self.st[qu].pb = -1;
    }

    /// the drafter for the next round: switch after dwell rounds when the other one's tokens per ms is margin higher
    fn next_mtp(&self, qu: usize) -> bool {
        let x = &self.st[qu];
        if x.since < self.sel.dwell {
            return x.mtp;
        }
        let (rm, rd) = self.dsel_rates();
        if x.mtp {
            rm * (1.0 + self.sel.margin) >= rd
        } else {
            rm > rd * (1.0 + self.sel.margin)
        }
    }

    /// the drafter choice's tokens per ms of an MTP round and of a DFlash2 round, as next_mtp compares them
    pub fn dsel_rates(&self) -> (f64, f64) {
        let s = &self.sel;
        let mut rd = 0.0;
        if s.model != 0 && s.tab.r > 0.0 && s.dc > 0.0 {
            rd = s.dt / s.dc; // tab.r: the rounds as they ran
        } else if self.dsl.on {
            for &k in self.dsl.levels() {
                rd = dmax(rd, s.d.ratio(k, None, k, None));
            }
        } else {
            rd = s.d.ratio(self.dkv, None, self.dkv, None);
        }
        (if s.model != 0 { self.mtp_rate() } else { s.m.ratio(self.k, None, self.k, None) }, rd)
    }

    /// DSel::model: an MTP round's tokens per ms under the confidence stop (s2_batch.h mtp_rate)
    fn mtp_ctx_extra(&self, k: i32, ctx: i32) -> f64 {
        if self.dsp_dsel_ctx && self.dsp_on && self.dsp_sl.on && ctx > 2048 {
            (self.dsp_sl.verify_ms_ctx(k + 1, ctx) - self.dsp_sl.verify_ms_ctx(k + 1, 0)).max(0.0)
        } else {
            0.0
        }
    }
    fn mtp_rate(&self) -> f64 {
        self.mtp_rate_ctx(0)
    }
    fn mtp_rate_ctx(&self, ctx: i32) -> f64 {
        let t = &self.sel.tab;
        let w = self.sel.prior;
        let mut g0 = t.g;
        if g0 < 0.0 {
            g0 = 0.0;
            let mut s = 1.0;
            for j in 2..=self.k.max(0) as usize {
                s *= self.sel.m.seed[j];
                g0 += s;
            }
        }
        let k0 = if t.k > 0.0 { t.k } else { self.k as f64 };
        let n0 = if t.n > 0.0 { t.n } else { dmax(self.k as f64, k0) };
        let c0 = t.verify(k0 + 1.0) + self.mtp_ctx_extra(k0.round() as i32, ctx) + t.m + t.e * (n0 - 1.0);
        let g = (self.sel.ag + w * g0) / (self.sel.an + w);
        let c = (self.sel.rc + w * c0) / (self.sel.rn + w);
        let pr = if self.dsp_dsel_ctx && self.dsp_mtp_probe > 0 { self.dsp_mtp_probe } else { self.sel.probe };
        (1.0 + self.sel.m.rate(1) * (1.0 + g)) / (c + t.p / pr as f64)
    }
    fn mtp_cost_ctx(&self, k: i32, nd: i32, ctx: i32) -> f64 {
        let t = &self.sel.tab;
        t.verify((k + 1) as f64) + self.mtp_ctx_extra(k, ctx) + t.m + t.e * (nd - 1).max(0) as f64
    }
    /// DSel::model: the table's costs in the drafter choice's estimates
    fn price(&mut self) {
        if self.sel.model == 0 {
            return;
        }
        let t = self.sel.tab;
        t.price(&mut self.sel.d, t.d, 0.0);
        t.price(&mut self.sel.m, t.m, t.e);
    }
    /// the drafter choice learns each request afresh. Its settings, the verify table included, stay
    fn restart(&mut self) {
        let s = &mut self.sel;
        s.d = s.d.fresh();
        s.m = s.m.fresh();
        s.rn = 0.0;
        s.rc = 0.0;
        s.an = 0.0;
        s.ag = 0.0;
        s.dn = 0.0;
        s.dt = 0.0;
        s.dc = 0.0;
        if self.dsp_on {
            self.dsp_sel = self.dsp_sel.fresh();
            self.dsp_sn = 0.0;
            self.dsp_st_tok = 0.0;
            self.dsp_sc = 0.0;
        }
    }
    /// each request starts from the seeds, with dsl's verify table
    fn ng_fresh(&mut self) {
        self.ngd = self.dsl.fresh();
        self.ngm = self.dsl.fresh();
        self.ngd.on = false;
        self.ngm.on = false;
    }
    /// the draft count for the next round of sessions qs: the k with the most expected tokens per ms of the round
    fn choose(&self, qs: &[i32]) -> i32 {
        if !self.adapt || qs.is_empty() {
            return self.k;
        }
        let (mut best, mut br) = (self.k, -1.0);
        for k in 1..=self.k {
            let mut e = 0.0;
            for &q in qs {
                let mut s = 1.0;
                e += 1.0;
                for j in 1..=k as usize {
                    s *= self.sl[q as usize].rate(j);
                    e += s;
                }
            }
            let r = e / self.cost.round(qs.len() as i32, k);
            if r > br * (1.0 + 1e-9) {
                br = r;
                best = k;
            }
        }
        best
    }

    fn check(&self, s: &StepBuf) -> Res<()> {
        if s.m() > self.max_rows {
            return Err(Stop::Refused(format!("s2: step of {} rows > max rows {}", s.m(), self.max_rows)));
        }
        Ok(())
    }

    /// chain steps for the sessions in qs, each holding d[1..=j0]. They fill d[j0+1..=k]
    fn chain(&mut self, qs: &[i32], evs: &[i32], k: i32, j0: i32) -> Res<()> {
        for &q in qs {
            self.st[q as usize].k = k;
        }
        let (cur_round, cur_active) = (self.cur_round, self.cur_active);
        let mut j = j0;
        while j < k && !qs.is_empty() {
            self.sc.begin(CHAIN, cur_round, cur_active);
            for (i, &q) in qs.iter().enumerate() {
                let x = &self.st[q as usize];
                let base = x.base();
                let ju = j as usize;
                self.sc.draft_rows(q, evs[i], base - 1 + j, &x.d, ju, 1);
            }
            self.sc.cls = row_class(self.sc.m());
            self.check(&self.sc)?;
            run_step(&self.e, &self.sc, &mut self.tc)?;
            for i in 0..self.sc.sess.len() {
                let row = self.sc.row0[i];
                let lp = self.dlp(self.sc.sess[i] as usize, (j + 1) as usize, row)?;
                let x = &mut self.st[self.sc.sess[i] as usize];
                x.d[(j + 1) as usize] = self.tc[row as usize];
                x.dlm[(j + 1) as usize] = lp;
            }
            j += 1;
        }
        Ok(())
    }

    /// the state setup shared by solo prompt() and the packed final row
    fn start_prompt(&mut self, q: i32, p: &SessIn) -> Res<()> {
        let qu = q as usize;
        if self.ring.q == q {
            // the slot's last session wrote the drafter's ring: keep its tokens
            let x = &self.st[qu];
            let n = (x.tokens.len() as i64).min(self.ring.end as i64).max(0) as usize;
            self.ring.tok.clear();
            self.ring.tok.extend_from_slice(&x.tokens[..n]);
            self.ring.q = -1;
        }
        let dsize = self.k.max(self.kmax()).max(1) as usize + 1; // K = 0 (DS41): d[1] still exists and stays unwritten
        let x = &mut self.st[qu];
        x.reset();
        self.wf_lp[qu] = [f32::NAN; DFL_B];
        x.first = p.first;
        x.chunk = p.chunk;
        x.n_gen = p.n_gen;
        x.dflash = p.dflash;
        x.ins_after = p.ins_after;
        x.ins_unless = p.ins_unless;
        x.ins_tokens.extend_from_slice(p.ins_tokens);
        x.on = true;
        if self.waterfill { x.tokens.reserve(p.prompt.len() + p.n_gen.max(0) as usize + DFL_B); }
        x.tokens.extend_from_slice(p.prompt);
        x.n = p.prompt.len() as i32;
        x.d.resize(dsize, 0);
        x.dlm.resize(dsize, f32::NAN);
        self.sl[qu] = SpecLen::default();
        if p.dflash && self.fresh_spec {
            self.dsl = self.dsl.fresh(); // GR8_S2_FRESH_SPEC
        }
        self.stats[qu].reset();
        let x = &mut self.st[qu];
        x.dfl = p.dflash;
        x.armed = p.ins_after >= 0;
        let dfl = x.dfl;
        let conc_admit = dfl && self.dsp_on && self.dsp_conc_max >= 2
            && (0..self.slots as i32).any(|o| o != q && self.active(o));
        if dfl && !conc_admit && self.sel.on {
            self.restart(); // the drafter choice learns each request afresh
        }
        if dfl && !conc_admit && self.ng.t.is_some() {
            self.ng_fresh();
        }
        self.dsp_slots[qu].reset();
        self.dsp_pld_idx[qu].clear();
        let has_dfl_pair = self.e.has_dfl() && self.e.has_dfl_start();
        let has_dsp_pair = self.dsp_on && self.e.has_dsp() && self.e.has_dsp_start();
        if dfl && !(has_dfl_pair || has_dsp_pair) {
            return Err(Stop::Refused("s2: DFlash2/DSpine session without drafter hooks".into()));
        }
        if dfl && !conc_admit && self.fresh_spec && self.dsp_on {
            self.dsp_sl = self.dsp_sl.fresh();
        }
        let max_blk = if dfl && self.dsp_on { DSP_KX as i32 } else if dfl || self.waterfill { DFL_B as i32 - 1 } else { 0 };
        let na = self.k.max(max_blk) as usize + 1;
        self.stats[qu].acc.resize(na, 0);
        self.st[qu].dl = [f32::NAN; DFL_B];
        let defer_dfl = conc_admit || (dfl && self.dsp_on && self.dsp_lazy_dfl && has_dfl_pair && has_dsp_pair && self.dsp_start_cand == CAND_DSP);
        let lo_dfl = if dfl && has_dfl_pair && !defer_dfl { self.e.dfl_start(q)? } else { 0 };
        let lo_dsp = if dfl && has_dsp_pair { self.e.dsp_start(q)? } else { 0 };
        self.st[qu].lo = if has_dfl_pair && !defer_dfl { lo_dfl } else { lo_dsp };
        self.dsp_slots[qu].lo = lo_dsp;
        self.dsp_slots[qu].ring_ready = dfl && has_dsp_pair;
        self.dsp_slots[qu].dfl_synced = !defer_dfl;
        if dfl && !conc_admit && self.reuse.mode != 0 {
            self.reuse_start(q);
        }
        if dfl && self.dsp_on {
            // start_cand encoding (matches CDspCfg doc): 0=auto (DSP if DSpine-only, DFL if tandem), 1=DFL, 2=DSP, 3=MTP
            let init_cand = if conc_admit {
                CAND_DSP
            } else if self.st[qu].mtp {
                CAND_MTP
            } else if !has_dfl_pair {
                CAND_DSP
            } else if self.dsp_start_cand == 2 {
                CAND_DSP
            } else if self.dsp_start_cand == 3 && self.k > 0 {
                CAND_MTP
            } else {
                CAND_DFL
            };
            self.dsp_slots[qu].cand = init_cand;
            self.st[qu].mtp = init_cand == CAND_MTP;
        }
        Ok(())
    }

    /// the prompt steps of session q as its own steps (rank.cuh mtp_sequence, prompt loop); false = finished by emit
    fn prompt(&mut self, q: i32, p: &SessIn, allow_mtp: bool) -> Res<bool> {
        let qu = q as usize;
        self.start_prompt(q, p)?;
        let n = self.st[qu].n;
        let ps = (n - p.first + p.chunk - 1) / p.chunk;
        for s in 0..ps {
            let left = n - p.first - s * p.chunk;
            let m = if left < p.chunk { left } else { p.chunk };
            let event = if s == ps - 1 { TAIL } else { ROUND };
            let pos0 = p.first + s * p.chunk;
            self.sm.begin(MAIN, -1, 0).event = event;
            self.sm.cls = row_class(m);
            self.sm.open(q, event);
            for r in 0..m {
                let pos = pos0 + r;
                let tgt = if pos + 1 < n { p.prompt[(pos + 1) as usize] } else { -1 };
                self.sm.r.push(Row { sess: q, tok: p.prompt[pos as usize], pos, spos: pos + 1, tgt });
            }
            self.sm.close();
            self.check(&self.sm)?;
            run_step(&self.e, &self.sm, &mut self.tm)?;
            if self.e.has_prompt() {
                self.e.prompt(q, m, pos0)?;
            }
            if s == ps - 1 {
                let mu = m as usize;
                let (c, _) = commit(&mut self.st[qu], &mut self.stats[qu], &self.tm[mu - 1..mu]);
                let x = &self.st[qu];
                if self.e.has_emit() && self.e.emit(q, &x.tokens[n as usize..(n + c) as usize], m - 1)? {
                    self.st[qu].done = true;
                    return Ok(false);
                }
            }
            if allow_mtp && self.k > 0 {
                // K = 0 or S > mtp_max_sess(): no draft step
                self.sd.begin(DRAFT, -1, 0).event = event;
                self.sd.cls = row_class(m);
                let x = &self.st[qu];
                let p1 = (pos0 + 1) as usize;
                self.sd.draft_rows(q, event, pos0, &x.tokens, p1, m as usize);
                self.check(&self.sd)?;
                run_step(&self.e, &self.sd, &mut self.td)?;
                self.st[qu].d[1] = self.td[(m - 1) as usize];
                let lp = self.dlp(qu, 1, m - 1)?;
                self.st[qu].dlm[1] = lp;
            }
            let x = &self.st[qu];
            let query = s == ps - 1 && x.force < 0 && x.warm == 0;
            if x.dfl {
                let tok0 = if query { self.tm[(m - 1) as usize] } else { 0 };
                let x_lo = x.lo;
                if !self.dsp_on {
                    let r = DflReq { sess: q, rows: m, pos0, tok0, lo: x_lo, query, phase: 0 };
                    self.drafts(q, &r)?;
                } else {
                    let cand = self.dsp_slots[qu].cand;
                    if self.e.has_dfl() && self.dsp_slots[qu].dfl_synced {
                        let r = DflReq { sess: q, rows: m, pos0, tok0, lo: x_lo, query: query && cand == CAND_DFL, phase: 0 };
                        self.drafts(q, &r)?;
                    }
                    if self.e.has_dsp() {
                        let mut pld_fired = false;
                        if query && cand == CAND_DSP {
                            if let Some((pk, ptok)) = self.dsp_pld_try(qu) {
                                let ds = &mut self.dsp_slots[qu];
                                ds.pld_k = pk;
                                ds.pld_tier = 1;
                                ds.sd[1..=pk as usize].copy_from_slice(&ptok[1..=pk as usize]);
                                pld_fired = true;
                            }
                        }
                        let slo = self.dsp_slots[qu].lo;
                        let r = DflReq { sess: q, rows: m, pos0, tok0, lo: slo, query: query && cand == CAND_DSP && !pld_fired, phase: 0 };
                        self.dsp_drafts(q, &r)?;
                        if query && cand == CAND_DSP && !pld_fired {
                            if let Some((pk, ptok)) = self.dsp_pld_val_try(qu) {
                                let ds = &mut self.dsp_slots[qu];
                                ds.pld_k = pk;
                                ds.pld_tier = 2;
                                ds.sd[1..=pk as usize].copy_from_slice(&ptok[1..=pk as usize]);
                            }
                        }
                    }
                }
            }
        }
        Ok(true)
    }

    /// the inserted tokens (positions x.force on) as session q's own steps, as its prompt steps run. Then the chain
    /// runs, unless the session drafts with DFlash2. The emit may finish the session
    fn forced(&mut self, q: i32) -> Res<()> {
        let qu = q as usize;
        if self.dsp_on && !self.dsp_slots[qu].mtp_hole && self.dsp_slots[qu].mtp_defer_from >= 0 {
            self.sync_mtp(q)?;
        }
        let (cur_round, cur_active) = (self.cur_round, self.cur_active);
        let (from, end, ev, chunk) = {
            let x = &mut self.st[qu];
            let r = (x.force, x.tokens.len() as i32, if x.rounds == 0 { DECODE1 } else { ROUND }, x.chunk);
            x.force = -1;
            r
        };
        let mut p0 = from;
        while p0 < end {
            let m = chunk.min(end - p0);
            let last = p0 + m == end;
            self.sm.begin(MAIN, cur_round, cur_active).event = ev;
            self.sm.cls = row_class(m);
            {
                let x = &self.st[qu];
                self.sm.open(q, ev);
                for r in 0..m {
                    let p = p0 + r;
                    self.sm.r.push(Row { sess: q, tok: x.tokens[p as usize], pos: p, spos: p + 1, tgt: -1 });
                }
                self.sm.close();
            }
            self.check(&self.sm)?;
            run_step(&self.e, &self.sm, &mut self.tm)?;
            let mu = m as usize;
            if last {
                let t = self.tm[mu - 1];
                self.st[qu].tokens.push(t);
                if self.e.has_emit() && self.e.emit(q, &self.tm[mu - 1..mu], m - 1)? {
                    self.st[qu].done = true;
                    return Ok(());
                }
            }
            if self.k > 0 && !(self.dsp_on && self.dsp_slots[qu].mtp_hole) {
                // K = 0 (DS41) or mtp_hole: no draft head, no draft step
                self.sd.begin(DRAFT, cur_round, cur_active).event = ev;
                self.sd.cls = row_class(m);
                let x = &self.st[qu];
                let p1 = (p0 + 1) as usize;
                self.sd.draft_rows(q, ev, p0, &x.tokens, p1, mu);
                self.check(&self.sd)?;
                run_step(&self.e, &self.sd, &mut self.td)?;
                self.st[qu].d[1] = self.td[mu - 1];
                let lp = self.dlp(qu, 1, m - 1)?;
                self.st[qu].dlm[1] = lp;
            }
            if self.st[qu].dfl {
                let tok0 = if last { self.tm[mu - 1] } else { 0 };
                let x_lo = self.st[qu].lo;
                if !self.dsp_on {
                    let r = DflReq { sess: q, rows: m, pos0: p0, tok0, lo: x_lo, query: last, phase: 0 };
                    self.drafts(q, &r)?;
                } else {
                    let cand = self.dsp_slots[qu].cand;
                    if self.e.has_dfl() && self.dsp_slots[qu].dfl_synced {
                        let r = DflReq { sess: q, rows: m, pos0: p0, tok0, lo: x_lo, query: last && cand == CAND_DFL, phase: 0 };
                        self.drafts(q, &r)?;
                    }
                    if self.e.has_dsp() {
                        let slo = self.dsp_slots[qu].lo;
                        let r = DflReq { sess: q, rows: m, pos0: p0, tok0, lo: slo, query: last && cand == CAND_DSP, phase: 0 };
                        self.dsp_drafts(q, &r)?;
                    }
                }
            }
            p0 += chunk;
        }
        if !self.st[qu].dfl {
            self.chain(&[q], &[ev], self.k, 1)?;
        } else if self.st[qu].mtp {
            self.kchain(q, ev)?;
        }
        Ok(())
    }

    /// 3-candidate tokens/ms comparison: (MTP, DFlash2, DSpine). Disabled candidates return -1.0.
    pub fn dsel_rates3(&self) -> (f64, f64, f64) {
        self.dsel_rates3_ctx(0)
    }
    fn dsel_rates3_ctx(&self, ctx: i32) -> (f64, f64, f64) {
        let (mut rm, mut rd) = self.dsel_rates();
        if self.dsp_dsel_ctx && self.sel.model != 0 {
            rm = self.mtp_rate_ctx(ctx);
        }
        if self.k == 0 || (self.dsp_lazy_mtp && self.sel.m.rounds == 0) {
            rm = -1.0;
        }
        // Empirical-Bayes prior (2.5 pseudo-rounds at 4.4 tok / 80 ms = 0.055 tok/ms) for 3-candidate
        // empirical tok/ms mode (GR8_S2_DSEL_MODEL=1 + r>0): prevents a single lucky probe (dn=1) or
        // brief early dip from evicting a high-acceptance drafter while letting real regime shifts switch cleanly.
        const EB_TOK: f64 = 11.0;
        const EB_MS: f64 = 200.0;
        let eb_dfl = if self.dsp_mtp_handoff > 0.0 { (1.0 - self.sel.d.rounds as f64 / 4.0).clamp(0.0, 1.0) } else { 1.0 };
        let eb_dsp = if self.dsp_mtp_handoff > 0.0 { (1.0 - self.dsp_sel.rounds as f64 / 4.0).clamp(0.0, 1.0) } else { 1.0 };
        if !self.e.has_dfl() {
            rd = -1.0;
        } else if self.sel.model != 0 && self.sel.tab.r > 0.0 && self.sel.dc > 0.0 {
            rd = (self.sel.dt + eb_dfl * EB_TOK) / (self.sel.dc + eb_dfl * EB_MS);
        }
        let rs = if !self.dsp_on || !self.e.has_dsp() {
            -1.0
        } else if self.dsp_age_r > 0.0 && self.dsp_sc > 0.0 {
            (self.dsp_st_tok + eb_dsp * EB_TOK) / (self.dsp_sc + eb_dsp * EB_MS)
        } else if self.dsp_sl.on {
            self.dsp_sel.best_rate(self.dsp_kv)
        } else {
            self.dsp_sel.ratio(self.dsp_kv, None, None)
        };
        (rm, rd, rs)
    }

    fn dsp_drafts(&mut self, q: i32, r: &DflReq) -> Res<()> {
        let o = self.e.dsp(r)?;
        if !r.query || r.phase == 1 {
            return Ok(());
        }
        let d = &mut self.dsp_slots[q as usize];
        d.sd[1..DSP_B].copy_from_slice(&o.tok[1..DSP_B]);
        d.sl[1..DSP_B].copy_from_slice(&o.lp[1..DSP_B]);
        d.dsp_have = true;
        d.dsp_have_k = DSP_KX as i32;
        Ok(())
    }

    fn dsp_obs_ctx(&mut self, c: i32, k: i32, ctx: i32) {
        if self.dsp_age_r <= 0.0 {
            return;
        }
        let f = self.dsp_sel.pos_decay;
        let cost = self.dsp_sl.verify_ms_ctx(k + 1, ctx) + self.dsp_sl.draft_round;
        self.dsp_sn = self.dsp_sn * f + 1.0;
        self.dsp_st_tok = self.dsp_st_tok * f + c as f64;
        self.dsp_sc = self.dsp_sc * f + cost;
    }

    fn dsp_obs_ctx_pld(&mut self, c: i32, k: i32, ctx: i32) {
        if self.dsp_age_r <= 0.0 {
            return;
        }
        let f = self.dsp_sel.pos_decay;
        let cost = self.dsp_sl.verify_ms_ctx(k + 1, ctx) + 0.4;
        self.dsp_sn = self.dsp_sn * f + 1.0;
        self.dsp_st_tok = self.dsp_st_tok * f + c as f64;
        self.dsp_sc = self.dsp_sc * f + cost;
    }

    /// Score a pending DSpine probe (spd[1..=dsp_kv] at spb + j) once a mismatch or all drafts are committed.
    fn dsp_probe_score(&mut self, qu: usize) {
        let spb = self.dsp_slots[qu].spb;
        if spb < 0 {
            return;
        }
        let have = self.st[qu].tokens.len() as i32 - 1 - spb;
        let n = self.dsp_kv.clamp(1, DSP_KX as i32);
        let mut b = 0;
        while b < n && b < have && self.dsp_slots[qu].spd[(b + 1) as usize] == self.st[qu].tokens[(spb + b + 1) as usize] {
            b += 1;
        }
        if b < n && b == have {
            return;
        }
        let spl = self.dsp_slots[qu].spl;
        self.dsp_sel.observe((b + 1).min(n), b, Some(&spl), 0.0);
        if self.dsp_sl.on {
            self.dsp_sl.observe((b + 1).min(n), b, Some(&spl), 0.0);
        }
        let k_opt = if self.dsp_sl.on {
            self.dsp_sl.choose_ctx(Some(&spl), n, spb, None)
        } else {
            n
        };
        self.dsp_obs_ctx(b.min(k_opt) + 1, k_opt, spb);
        self.dsp_slots[qu].spb = -1;
    }

    fn score3(&mut self, q: i32, cand: i32, k: i32, a: i32, pe: f64, ctx: i32) {
        let qu = q as usize;
        let ml_on = self.ks.mode != 0;
        if cand == CAND_DSP {
            let sl = self.dsp_slots[qu].sl;
            self.dsp_sel.observe(k, a, Some(&sl), 0.0);
            self.dsp_obs_ctx(a + 1, k, ctx);
            let skip_lazy_m = self.dsp_lazy_mtp && self.dsp_mtp_handoff > 0.0 && !self.dsp_slots[qu].mtp_tried;
            if self.k > 0 && self.dsp_slots[qu].mtp_defer_from < 0 && !self.dsp_slots[qu].mtp_hole && !skip_lazy_m {
                let d1_ok = (self.st[qu].d[1] == self.tm[0]) as i32;
                let mut dlm_buf = [f32::NAN; 16];
                let dlm_len = self.st[qu].dlm.len().min(16);
                dlm_buf[..dlm_len].copy_from_slice(&self.st[qu].dlm[..dlm_len]);
                let ml = if ml_on { Some(&dlm_buf[..dlm_len]) } else { None };
                self.sel.m.observe(1, d1_ok, ml, 0.0);
            }
            if self.sel.model != 0 && self.sel.tab.r > 0.0 {
                self.sel.dn *= self.sel.tab.r;
                self.sel.dt *= self.sel.tab.r;
                self.sel.dc *= self.sel.tab.r;
            }
            self.probe_score(qu);
            return;
        }
        if cand == CAND_DFL {
            let dl = self.st[qu].dl;
            self.sel.d.observe(k, a, Some(&dl), 0.0);
            if self.k > 0 {
                let d1_ok = (self.st[qu].d[1] == self.tm[0]) as i32;
                let mut dlm_buf = [f32::NAN; 16];
                let dlm_len = self.st[qu].dlm.len().min(16);
                dlm_buf[..dlm_len].copy_from_slice(&self.st[qu].dlm[..dlm_len]);
                let ml = if ml_on { Some(&dlm_buf[..dlm_len]) } else { None };
                self.sel.m.observe(1, d1_ok, ml, 0.0);
            }
            self.dfl_obs(a + 1, k);
            if self.dsp_age_r > 0.0 {
                self.dsp_sn *= self.dsp_age_r;
                self.dsp_st_tok *= self.dsp_age_r;
                self.dsp_sc *= self.dsp_age_r;
            }
            self.dsp_probe_score(qu);
            return;
        }
        // CAND_MTP
        self.score(q, k, a, pe);
        if self.dsp_age_r > 0.0 {
            self.dsp_sn *= self.dsp_age_r;
            self.dsp_st_tok *= self.dsp_age_r;
            self.dsp_sc *= self.dsp_age_r;
        }
        self.dsp_probe_score(qu);
    }

    fn next_cand3(&self, qu: usize) -> i32 {
        let cur = self.dsp_slots[qu].cand;
        let warm_dwell = self.sel.dwell.min(6);
        if self.st[qu].since < warm_dwell {
            return cur;
        }
        let (mut rm, mut rd, rs) = self.dsel_rates3_ctx(self.st[qu].base());
        if self.dsp_slots[qu].mtp_hole {
            rm = -1.0;
        }
        if !self.dsp_slots[qu].dfl_synced
            && self.dsp_fix_dfl_sync > 0
            && (self.dsp_fix_dfl_sync == 1 || self.st[qu].n >= self.dsp_fix_dfl_sync)
        {
            rd = -1.0;
        }
        // DSel3 v6: zero-contention direct handoff to MTP on low-acceptance prompts when lazy_mtp=1.
        // Fires at most once while MTP is unmeasured (sel.m.rounds == 0) after >= 14 DSpine rounds,
        // so fast prompts pay zero MTP overhead and slow prompts switch cleanly without parallel contention.
        let mtp_handoff_hit = if self.dsp_mtp_handoff >= 1.0 {
            self.dsp_sel.rounds >= 24 && (self.dsp_sel.got_sum / (self.dsp_sel.rounds as f64)) < self.dsp_mtp_handoff
        } else {
            self.dsp_sel.rounds >= 14 && rs > 0.0 && rs < self.dsp_mtp_handoff
        };
        if self.dsp_mtp_handoff > 0.0
            && self.dsp_lazy_mtp
            && !self.dsp_slots[qu].mtp_hole
            && cur == CAND_DSP
            && self.k > 0
            && !self.dsp_slots[qu].mtp_tried
            && self.dsp_sel.rounds >= 14
            && self.st[qu].since >= self.sel.dwell
            && mtp_handoff_hit
        {
            let pending = if self.dsp_slots[qu].mtp_defer_from >= 0 {
                (self.st[qu].base() - self.dsp_slots[qu].mtp_defer_from).max(0)
            } else {
                0
            };
            if pending <= 960 {
                return CAND_MTP;
            }
        }
        let rates = [rm, rd, rs];
        let cur_r = rates[cur.clamp(0, 2) as usize];
        let mut best_c = cur;
        let mut best_r = cur_r;
        for c in 0..3 {
            if rates[c] > best_r {
                best_r = rates[c];
                best_c = c as i32;
            }
        }
        let warm_pair = cur != CAND_MTP && best_c != CAND_MTP;
        if !warm_pair && self.st[qu].since < self.sel.dwell {
            return cur;
        }
        // Symmetric minimum empirical evidence (>= 1.5 effective samples) for warm DSpine <-> DFlash2 switches.
        if cur == CAND_DSP && best_c == CAND_DFL && self.sel.model != 0 && self.sel.tab.r > 0.0 && self.sel.dn < 1.5 {
            return cur;
        }
        if cur == CAND_DFL && best_c == CAND_DSP && self.dsp_age_r > 0.0 && self.dsp_sn < 1.5 {
            return cur;
        }
        if self.dsp_mtp_handoff == 0.0 && self.dsp_lazy_mtp && cur == CAND_DSP && best_c == CAND_MTP && self.dsp_slots[qu].mtp_defer_from >= 0 {
            let pending = (self.st[qu].base() - self.dsp_slots[qu].mtp_defer_from).max(0);
            if pending >= 32 && cur_r >= 0.036 && best_r <= cur_r * 1.30 {
                return cur;
            }
        }
        let eff_margin = if warm_pair {
            self.sel.margin.min(0.08)
        } else {
            self.sel.margin
        };
        if best_c != cur && (cur_r <= 0.0 || best_r > cur_r * (1.0 + eff_margin)) {
            best_c
        } else {
            cur
        }
    }

    /// 3-candidate tandem round for a solo session when DSpine is enabled (alone or in tandem with DFlash2 + MTP).
    fn round_dfl_tandem(&mut self, q: i32) -> Res<()> {
        let qu = q as usize;
        let (cur_round, cur_active) = (self.cur_round, self.cur_active);
        let base = self.st[qu].base();
        let cand = self.dsp_slots[qu].cand;
        let pld_k = self.dsp_slots[qu].pld_k;
        let pld_tier = self.dsp_slots[qu].pld_tier;
        self.dsp_slots[qu].pld_k = 0;
        self.dsp_slots[qu].pld_tier = 0;
        let m = cand == CAND_MTP;
        let mut pe = 0.0;
        let mut k = if pld_k > 0 {
            pld_k.min(self.dsp_kv)
        } else if cand == CAND_MTP {
            if self.ks.mode != 0 {
                self.kverify(q, &mut pe)
            } else {
                self.st[qu].k
            }
        } else if cand == CAND_DSP {
            let kv_cap = if self.dsp_slots[qu].dsp_have_k > 0 { self.dsp_kv.min(self.dsp_slots[qu].dsp_have_k) } else { self.dsp_kv };
            if self.dsp_sl.on {
                let mr = if self.dsp_fast_cal > 0.0 {
                    let ds = &self.dsp_slots[qu];
                    let (def_prior, lo, hi) = if self.dsp_sl.direct_lp > 0.0 { (1.0, 0.22, 4.25) } else { (4.0, 0.65, 1.80) };
                    let prior = if self.dsp_fc_prior > 0.0 { self.dsp_fc_prior } else { def_prior };
                    let raw = ((ds.cal_miss_got + prior) / (ds.cal_miss_pred + prior)).clamp(lo, hi);
                    1.0 + self.dsp_fast_cal * (raw - 1.0)
                } else {
                    1.0
                };
                self.dsp_sl.choose_ctx_cal(Some(&self.dsp_slots[qu].sl), kv_cap, base, mr, self.dsp_cont_p, Some(&mut pe))
            } else {
                kv_cap
            }
        } else if self.dsl.on {
            self.dsl.choose(Some(&self.st[qu].dl), self.dkv, self.dkv, Some(&mut pe))
        } else {
            self.dkv
        };

        let mut dr = [0i32; 16];
        {
            let src: &[i32] = if pld_k > 0 || cand == CAND_DSP {
                &self.dsp_slots[qu].sd
            } else if cand == CAND_MTP {
                &self.st[qu].d
            } else {
                &self.st[qu].dd
            };
            let n = src.len().min(dr.len());
            dr[..n].copy_from_slice(&src[..n]);
        }
        let mut nd = [0i32; DFL_B];
        let (mut ne, mut de) = (0.0, 0.0);
        let nk = if pld_k == 0 && cand != CAND_DSP && self.ng.t.is_some() {
            self.ngram_pick(q, base, m, k, &mut nd, &mut ne, &mut de)
        } else {
            0
        };
        let kd = k;
        if nk != 0 {
            dr[..DFL_B].copy_from_slice(&nd);
            k = nk;
        }
        k = k.clamp(0, (dr.len() - 1) as i32);
        let ev = if self.st[qu].rounds == 0 { DECODE1 } else { ROUND };
        self.sm.begin(MAIN, cur_round, cur_active).event = ev;
        {
            let x = &self.st[qu];
            self.sm.open(q, ev);
            for r in 0..=k {
                let tok = if r > 0 { dr[r as usize] } else { x.tokens[base as usize] };
                self.sm.r.push(Row { sess: q, tok, pos: base + r, spos: base + r + 1, tgt: -1 });
            }
            self.sm.close();
        }
        self.sm.cls = row_class(if m && self.ks.mode == 0 && nk == 0 && pld_k == 0 { self.k + 1 } else { k + 1 });
        self.check(&self.sm)?;
        run_step(&self.e, &self.sm, &mut self.tm)?;
        let mut a = 0;
        while a < k && dr[(a + 1) as usize] == self.tm[a as usize] {
            a += 1;
        }
        let (c, kept) = commit(&mut self.st[qu], &mut self.stats[qu], &self.tm[..(a + 1) as usize]);
        if pld_k == 0 && nk == 0 && cand == CAND_DFL && self.dsl.on {
            self.dsl.observe(k, a, Some(&self.st[qu].dl), pe);
        }
        if pld_k == 0 && nk == 0 && cand == CAND_DSP && self.dsp_sl.on {
            let sl = self.dsp_slots[qu].sl;
            if self.dsp_fast_cal > 0.0 {
                let mut mp = 0.0;
                let mut mg = 0.0;
                let kc = k.clamp(0, DSP_KX as i32);
                let mut j = 1;
                while j <= kc && j <= a + 1 {
                    let p = self.dsp_sl.cond_cal(j as usize, sl[j as usize], 1.0, self.dsp_cont_p);
                    mp += (1.0 - p).max(0.0);
                    if j > a {
                        mg += 1.0;
                    }
                    j += 1;
                }
                let ds = &mut self.dsp_slots[qu];
                let dec = if self.dsp_fc_dec > 0.0 { self.dsp_fc_dec } else if self.dsp_sl.direct_lp > 0.0 { 0.62 } else { 0.90 };
                ds.cal_miss_pred = ds.cal_miss_pred * dec + mp;
                ds.cal_miss_got = ds.cal_miss_got * dec + mg;
            }
            self.dsp_sl.observe(k, a, Some(&sl), pe);
        }
        if pld_k > 0 {
            if self.sel.on {
                if cand == CAND_DSP {
                    if pld_tier == 2 {
                        self.dsp_obs_ctx(a + 1, k, base);
                    } else {
                        self.dsp_obs_ctx_pld(a + 1, k, base);
                    }
                    self.probe_score(qu);
                } else if cand == CAND_MTP {
                    self.dsp_probe_score(qu);
                }
            }
        } else if nk == 0 && self.sel.on {
            self.score3(q, cand, k, a, pe, base);
        }
        if nk != 0 {
            self.ngram_score(q, m, kd, a, de);
            let s = &mut self.stats[qu];
            s.ngram_rounds += 1;
            s.ngram_drafted += k as i64;
            s.ngram_acc += a as i64;
        }
        if self.e.has_round() {
            self.e.round(q, self.stats[qu].rounds, base, a, k)?;
        }
        {
            let s = &mut self.stats[qu];
            s.rounds += 1;
            s.tokens += (a + 1) as i64;
            if (a as usize) < s.acc.len() {
                s.acc[a as usize] += 1;
            }
            s.drafted += k as i64;
            if pld_k > 0 {
                let ds = &mut self.dsp_slots[qu];
                ds.pld_rounds += 1;
                ds.pld_drafted += k as i64;
                ds.pld_tokens += (a + 1) as i64;
                if cand == CAND_DSP {
                    ds.dsp_rounds += 1;
                    ds.dsp_drafted += k as i64;
                    ds.dsp_tokens += (a + 1) as i64;
                } else if cand == CAND_MTP {
                    s.mtp_rounds += 1;
                }
            } else if nk != 0 {
            } else if cand == CAND_MTP {
                s.mtp_rounds += 1;
            } else if cand == CAND_DFL {
                s.dfl_rounds += 1;
            } else {
                let ds = &mut self.dsp_slots[qu];
                ds.dsp_rounds += 1;
                ds.dsp_drafted += k as i64;
                ds.dsp_tokens += (a + 1) as i64;
            }
        }
        self.st[qu].rounds += 1;
        {
            let x = &self.st[qu];
            let b1 = (base + 1) as usize;
            if self.e.has_emit() && self.e.emit(q, &x.tokens[b1..b1 + c as usize], 0)? {
                self.st[qu].done = true;
                return Ok(());
            }
        }

        let tok_a = self.tm[a as usize];
        let dn = kept.min(a) + 1;
        let forced = self.st[qu].force >= 0;

        // Decide next candidate and probes BEFORE self.sd (reads nothing self.sd writes),
        // enabling GR8_DRAFT_PAR overlap of the primary drafter step under MTP first-form!
        let mut next_c = cand;
        let mut probe_dfl = false;
        let mut probe_dsp = false;
        let mut wake_dfl = false;
        let mut par_kind: i32 = -1; // -1 none, 1 dfl phase 1..2, 2 dsp phase 1..2
        let mut par_req = DflReq::default();
        let mut defer_mtp_round = false;
        let mut pld_fired = false;

        if !forced {
            next_c = if self.sel.on && !self.dsp_det_debug { self.next_cand3(qu) } else { cand };
            let (rm, rd, rs) = if self.sel.on { self.dsel_rates3_ctx(base) } else { (0.0, 0.0, 0.0) };
            if self.ks.log && self.sel.on {
                let nm = cstr(match next_c { CAND_MTP => "mtp", CAND_DFL => "dfl", _ => "dsp" });
                let mut l = String::new();
                cfmt!(
                    l,
                    "# dsel3 round %ld slot %d rm %.6f rd %.6f rs %.6f next %s\n",
                    self.cur_round,
                    q,
                    rm,
                    rd,
                    rs,
                    nm.as_ptr()
                );
                stderr_line(&l);
            }
            if self.st[qu].warm != 0 {
                if base + a + 1 < self.st[qu].warm {
                    next_c = CAND_MTP;
                } else {
                    self.st[qu].warm = 0;
                    next_c = if self.e.has_dfl() && self.dsp_start_cand != CAND_DSP { CAND_DFL } else { CAND_DSP };
                }
            }
            if next_c != cand {
                self.st[qu].since = 0;
                self.stats[qu].switches += 1;
            }
            self.st[qu].since += 1;
            self.dsp_slots[qu].cand = next_c;
            if next_c == CAND_MTP {
                self.dsp_slots[qu].mtp_tried = true;
            }
            self.st[qu].mtp = next_c == CAND_MTP;

            let warm_done = self.st[qu].warm == 0;
            let probe_period = self.sel.probe.max(1);
            let mtp_probe_p = if self.dsp_mtp_probe > 0 { self.dsp_mtp_probe } else { probe_period };
            if self.sel.on && warm_done && !self.dsp_det_debug {
                self.st[qu].mn += 1;
                let mn = self.st[qu].mn;
                if next_c == CAND_DFL && self.e.has_dsp() && self.dsp_slots[qu].spb < 0 {
                    let never_seen = self.dsp_sn == 0.0 && self.dsp_sel.rounds == 0;
                    let slow_p = if self.dsp_sel.rounds >= 2 && rd > 0.0 && rs < 0.85 * rd {
                        probe_period * 4
                    } else if (rd > 0.0 && rd < 0.054) || (self.dsp_sel.rounds >= 2 && rd > 0.0 && rs < 0.95 * rd) {
                        probe_period * 2
                    } else {
                        probe_period
                    };
                    if never_seen || mn % slow_p == 0 {
                        probe_dsp = true;
                    }
                } else if next_c == CAND_DSP && self.e.has_dfl() && self.st[qu].pb < 0 {
                    if !self.dsp_slots[qu].dfl_synced {
                        if self.dsp_mtp_handoff == 0.0 && self.dsp_sel.rounds >= 16 && rs > 0.0 && rs < 0.032 && self.e.has_dfl_start() {
                            wake_dfl = true;
                        }
                    } else {
                        let never_seen = self.sel.dn == 0.0 && self.sel.d.rounds == 0;
                        let slow_p = if rs >= 0.068 || (self.sel.d.rounds >= 2 && rs > 0.0 && rd < 0.85 * rs) {
                            probe_period * 4
                        } else if self.sel.d.rounds >= 2 && rs > 0.0 && rd < 0.95 * rs {
                            probe_period * 2
                        } else {
                            probe_period
                        };
                        if a + 1 <= DFL_B as i32 && ((never_seen && rs < 0.068) || mn % slow_p == 0) {
                            probe_dfl = true;
                        }
                    }
                } else if next_c == CAND_MTP && mn % mtp_probe_p == 0 {
                    let dfl_avail = self.e.has_dfl() && self.dsp_slots[qu].dfl_synced;
                    let rr = self.dsp_slots[qu].probe_rr;
                    self.dsp_slots[qu].probe_rr = rr.wrapping_add(1);
                    let try_dsp_first = (rr & 1) == 1 || !dfl_avail;
                    if try_dsp_first && self.e.has_dsp() && self.dsp_slots[qu].spb < 0 {
                        probe_dsp = true;
                    } else if dfl_avail && self.st[qu].pb < 0 {
                        probe_dfl = true;
                    } else if self.e.has_dsp() && self.dsp_slots[qu].spb < 0 {
                        probe_dsp = true;
                    }
                    if self.dsp_mtp_handoff == 0.0 && !self.dsp_slots[qu].dfl_synced && self.e.has_dfl() && self.e.has_dfl_start() && self.dsp_sel.rounds >= 16 && rs > 0.0 && rs < 0.032 {
                        wake_dfl = true;
                    }
                }
            }

            let wake_mtp = !self.dsp_slots[qu].mtp_hole && self.dsp_mtp_handoff == 0.0 && self.dsp_lazy_mtp && self.dsp_slots[qu].mtp_defer_from >= 0
                && self.dsp_sel.rounds >= 16 && rs > 0.0 && rs < 0.032;
            let mtp_pending_after = if self.dsp_slots[qu].mtp_defer_from >= 0 {
                (base + dn) - self.dsp_slots[qu].mtp_defer_from
            } else {
                dn
            };
            defer_mtp_round = self.dsp_slots[qu].mtp_hole || (self.dsp_lazy_mtp && !forced && next_c == CAND_DSP && self.k > 0
                && !wake_dfl && !wake_mtp && mtp_pending_after <= 960);

            if !probe_dsp && (next_c == CAND_DSP || (next_c == CAND_MTP && !probe_dfl)) {
                if let Some((pk, ptok)) = self.dsp_pld_try(qu) {
                    let ds = &mut self.dsp_slots[qu];
                    ds.pld_k = pk;
                    ds.pld_tier = 1;
                    ds.sd[1..=pk as usize].copy_from_slice(&ptok[1..=pk as usize]);
                    pld_fired = true;
                }
            }

            if self.par && self.k > 0 && !defer_mtp_round && (self.dsp_mtp_handoff == 0.0 || self.dsp_slots[qu].mtp_defer_from < 0) {
                if next_c == CAND_DSP && self.e.has_dsp() {
                    par_kind = CAND_DSP;
                    par_req = DflReq {
                        sess: q,
                        rows: a + 1,
                        pos0: base,
                        tok0: tok_a,
                        lo: self.dsp_slots[qu].lo,
                        query: !pld_fired,
                        phase: 1,
                    };
                    self.dsp_drafts(q, &par_req)?;
                } else if next_c == CAND_DFL && self.e.has_dfl() && a + 1 <= DFL_B as i32 {
                    par_kind = CAND_DFL;
                    par_req = DflReq {
                        sess: q,
                        rows: a + 1,
                        pos0: base,
                        tok0: tok_a,
                        lo: self.st[qu].lo,
                        query: true,
                        phase: 1,
                    };
                    self.drafts(q, &par_req)?;
                } else if next_c == CAND_MTP {
                    if self.e.has_dfl() && self.dsp_slots[qu].dfl_synced && a + 1 <= DFL_B as i32 {
                        par_kind = CAND_DFL;
                        par_req = DflReq {
                            sess: q,
                            rows: a + 1,
                            pos0: base,
                            tok0: tok_a,
                            lo: self.st[qu].lo,
                            query: probe_dfl,
                            phase: 1,
                        };
                        self.drafts(q, &par_req)?;
                    } else if self.e.has_dsp() {
                        par_kind = CAND_DSP;
                        par_req = DflReq {
                            sess: q,
                            rows: a + 1,
                            pos0: base,
                            tok0: tok_a,
                            lo: self.dsp_slots[qu].lo,
                            query: probe_dsp,
                            phase: 1,
                        };
                        self.dsp_drafts(q, &par_req)?;
                    }
                }
            }
        }

        // E9: reuse single defer_mtp_round decision computed above
        let defer_mtp = defer_mtp_round;

        if self.k > 0 && !self.dsp_slots[qu].mtp_hole {
            if defer_mtp {
                if self.dsp_slots[qu].mtp_defer_from < 0 {
                    self.dsp_slots[qu].mtp_defer_from = base;
                }
                self.dsp_slots[qu].mtp_defer_to = base + dn;
            } else if self.dsp_slots[qu].mtp_defer_from >= 0 {
                // Save current MAIN m.x[0..dn) into mtp_x_ring before replaying [defer_from..base+dn)
                if self.e.has_dsp() {
                    let save_req = DflReq { sess: q, rows: dn, pos0: base, tok0: 0, lo: 0, query: false, phase: 4 };
                    self.e.dsp(&save_req)?;
                }
                self.dsp_slots[qu].mtp_defer_to = base + dn;
                self.sync_mtp(q)?;
            } else {
                self.sd.begin(DRAFT, cur_round, cur_active).event = ev;
                {
                    let x = &self.st[qu];
                    let b1 = (base + 1) as usize;
                    self.sd.draft_rows(q, ev, base, &x.tokens, b1, dn as usize);
                }
                self.sd.cls = row_class(self.sd.m());
                self.check(&self.sd)?;
                run_step(&self.e, &self.sd, &mut self.td)?;
                self.st[qu].d[1] = self.td[(dn - 1) as usize];
                let lp = self.dlp(qu, 1, dn - 1)?;
                self.st[qu].dlm[1] = lp;
            }
        }

        if forced {
            if self.e.has_dfl() && self.dsp_slots[qu].dfl_synced {
                let lo = self.st[qu].lo;
                self.drafts(q, &DflReq { sess: q, rows: dn, pos0: base, tok0: 0, lo, query: false, phase: 0 })?;
            }
            if self.e.has_dsp() {
                let slo = self.dsp_slots[qu].lo;
                self.dsp_drafts(q, &DflReq { sess: q, rows: dn, pos0: base, tok0: 0, lo: slo, query: false, phase: 0 })?;
            }
            self.st[qu].pb = -1;
            self.dsp_slots[qu].spb = -1;
            return Ok(());
        }

        // Complete overlapped primary drafter first (frees shared fabf before secondary step)
        if par_kind == CAND_DFL {
            par_req.phase = 2;
            self.drafts(q, &par_req)?;
        } else if par_kind == CAND_DSP {
            par_req.phase = 2;
            self.dsp_drafts(q, &par_req)?;
        }

        if self.e.has_dfl() && self.dsp_slots[qu].dfl_synced && par_kind != CAND_DFL {
            let lo = self.st[qu].lo;
            let r = DflReq {
                sess: q,
                rows: a + 1,
                pos0: base,
                tok0: tok_a,
                lo,
                query: next_c == CAND_DFL || probe_dfl,
                phase: 0,
            };
            self.drafts(q, &r)?;
        }
        if self.e.has_dsp() && par_kind != CAND_DSP {
            let slo = self.dsp_slots[qu].lo;
            let r = DflReq {
                sess: q,
                rows: a + 1,
                pos0: base,
                tok0: tok_a,
                lo: slo,
                query: (next_c == CAND_DSP && !pld_fired) || probe_dsp,
                phase: 0,
            };
            self.dsp_drafts(q, &r)?;
        }
        if next_c == CAND_DSP && !pld_fired && !probe_dsp && self.e.has_dsp() {
            if let Some((pk, ptok)) = self.dsp_pld_val_try(qu) {
                let ds = &mut self.dsp_slots[qu];
                ds.pld_k = pk;
                ds.pld_tier = 2;
                ds.sd[1..=pk as usize].copy_from_slice(&ptok[1..=pk as usize]);
            }
        }
        if wake_dfl && !self.dsp_slots[qu].dfl_synced && self.e.has_dfl_start() {
            let lo_dfl = self.e.dfl_start(q)?;
            self.st[qu].lo = lo_dfl;
            self.dsp_slots[qu].dfl_synced = true;
        }
        if probe_dfl {
            let x = &mut self.st[qu];
            x.pb = base + a + 1;
            x.pd = x.dd;
            x.pl = x.dl;
        }
        if probe_dsp {
            let ds = &mut self.dsp_slots[qu];
            ds.spb = base + a + 1;
            ds.spd = ds.sd;
            ds.spl = ds.sl;
        }
        if next_c == CAND_DFL {
            self.st[qu].pb = -1;
        }
        if next_c == CAND_DSP {
            self.dsp_slots[qu].spb = -1;
        }
        if next_c == CAND_MTP && self.k > 0 && !pld_fired && !self.dsp_slots[qu].mtp_hole {
            self.kchain(q, ev)?;
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::dsp_spec::DspBatchDrafts;
    use std::cell::RefCell;

    /// the token at position pos + 1; MTP drafts are always right
    fn target(pos: i32) -> i32 {
        (pos * 37 + 11) % 997
    }

    #[derive(Default)]
    struct Fake {
        steps: RefCell<Vec<(i32, i32, i32)>>, // kind, rows, class
        got: RefCell<Vec<i32>>,
        wire: RefCell<Vec<StepBuf>>,
        lp: bool,
        dfl: bool,
    }

    impl Engine for Fake {
        fn run(&self, s: &StepBuf, out: &mut [i32]) -> Res<()> {
            self.steps.borrow_mut().push((s.kind, s.m(), s.cls));
            self.wire.borrow_mut().push(s.clone());
            for (o, r) in out.iter_mut().zip(&s.r) {
                *o = target(if s.kind == MAIN { r.pos } else { r.spos - 1 });
            }
            Ok(())
        }
        fn has_round(&self) -> bool {
            false
        }
        fn round(&self, _: i32, _: i64, _: i32, _: i32, _: i32) -> Res<()> {
            Ok(())
        }
        fn has_prompt(&self) -> bool {
            false
        }
        fn prompt(&self, _: i32, _: i32, _: i32) -> Res<()> {
            Ok(())
        }
        fn has_emit(&self) -> bool {
            true
        }
        fn emit(&self, _: i32, toks: &[i32], _: i32) -> Res<bool> {
            self.got.borrow_mut().extend_from_slice(toks);
            Ok(false)
        }
        fn has_dfl(&self) -> bool {
            self.dfl
        }
        fn dfl(&self, r: &DflReq) -> Res<DflDrafts> {
            assert!(self.dfl);
            Quiet.dfl(r)
        }
        fn has_dfl_start(&self) -> bool {
            self.dfl
        }
        fn dfl_start(&self, _: i32) -> Res<i32> {
            assert!(self.dfl);
            Ok(0)
        }
        fn has_lp(&self) -> bool {
            self.lp
        }
        fn lp(&self, _: i32) -> Res<f32> {
            assert!(self.lp);
            Ok(-1.0)
        }
    }

    /// Every Batch field named. The C++ facade's learn record (s2_batch.h Batch::learn_fields) hashes, in order: K,
    /// max_rows, mtp_sessions, sess_drafts, adapt, dkv, par, fresh_spec (the facade's copies of the settings), dsl, sel,
    /// ks, reuse, ng, ngd, ngm, ring, cost, sl, round_no, cur_round, cur_active, st, stats. ks, reuse, ng and cost are
    /// the facade's copies too. The rest come through g6s2_batch_spec_len, _dsel_state, _learn, _slot and _stats. A new
    /// field fails to compile here until it is exported to the learn record or marked as left out.
    #[allow(dead_code)]
    fn learn_record_covers<E: Engine>(b: Batch<E>) {
        let Batch {
            e: _, // the hooks
            k: _,
            max_rows: _,
            slots: _, // S2N_SLOTS: the vectors' length
            mtp_sessions: _,
            sess_drafts: _,
            adapt: _,
            waterfill: _, // agreed boot settings, recorded by the facade when enabled
            wf_margin: _,
            wf_ng_shared_only: _, // agreed setting in optional facade learn record
            wf_lp: _, // exported by g6s2_batch_waterfill_lp
            dkv: _,
            dfl_verify_cap: _,
            par: _,
            fresh_spec: _,
            dsl: _,
            sel: _,
            ks: _,
            reuse: _,
            ng: _,
            ngd: _,
            ngm: _,
            ring: _,
            cost: _,
            sl: _,
            round_no: _,
            cur_round: _,
            cur_active: _,
            dsp_on: _,
            dsp_kv: _,
            dsp_sl: _,
            dsp_sel: _,
            dsp_start_cand: _,
            dsp_probe_extra: _,
            dsp_age_r: _,
            dsp_sn: _,
            dsp_st_tok: _,
            dsp_sc: _,
            dsp_lazy_dfl: _,
            dsp_lazy_mtp: _,
            dsp_fast_cal: _,
            dsp_cont_p: _,
            dsp_promote_warm: _,
            dsp_det_debug: _,
            dsp_mtp_handoff: _,
            dsp_pld: _,
            dsp_mtp_probe: _,
            dsp_pld_min_ctx: _,
            dsp_fix_dfl_sync: _,
            dsp_dsel_ctx: _,
            dsp_pld_val: _,
            dsp_fc_dec: _,
            dsp_fc_prior: _,
            dsp_slots: _,
            dsp_pld_idx: _,
            st: _,
            stats: _,
            // step and output buffers, refilled by every step
            sm: _,
            sd: _,
            sc: _,
            tm: _,
            td: _,
            tc: _,
            solo_engine: _,
            dsp_conc_max: _,
            dsp_conc_mtp: _,
            dsp_conc_last_n: _,
            dsp_conc_since: _,
            dsp_conc_probe_n: _,
            dsp_conc_dsp_tok: _,
            dsp_conc_dsp_ms: _,
            dsp_conc_mtp_tok: _,
            dsp_conc_mtp_ms: _,
            dsp_conc_mb: _,
            dsp_conc_dms: _,
            dsp_conc_m48_min_s: _,
        } = b;
    }

    fn session(prompt: &[i32], n_gen: i32) -> SessIn<'_> {
        SessIn {
            prompt,
            first: prompt.len() as i32 - 1,
            chunk: 4,
            n_gen,
            dflash: false,
            ins_after: -1,
            ins_unless: -1,
            ins_tokens: &[],
        }
    }

    // A wire-field fingerprint, not Rust object bytes (Vec pointers and padding are not wire data).
    fn wire_hash(h: &mut u64, steps: &[StepBuf]) {
        let mut word = |v: i64| {
            for b in v.to_le_bytes() { *h = (*h ^ b as u64).wrapping_mul(1099511628211); }
        };
        for s in steps {
            for v in [s.kind as i64, s.event as i64, s.cls as i64, s.round, s.round_active as i64] { word(v); }
            for v in [&s.sess, &s.row0, &s.rows, &s.ctx, &s.ev] {
                word(v.len() as i64);
                for &x in v { word(x as i64); }
            }
            word(s.r.len() as i64);
            for r in &s.r {
                for v in [r.sess, r.tok, r.pos, r.spos, r.tgt] { word(v as i64); }
            }
        }
    }

    #[test]
    fn legacy_wire_fingerprint_5000_rounds() {
        let prompt: Vec<i32> = (0..8).map(|p| target(p - 1)).collect();
        let mut h = 1469598103934665603;
        for n in [1, 2, 4, 8] {
            let mut b = Batch::new(3, 32, 8, false, false, Cost::default(), Fake::default());
            b.set_adapt(true);
            let act: Vec<i32> = (0..n).rev().collect();
            let ss = vec![session(&prompt, 100_000); n as usize];
            b.admit(&act, &ss).unwrap();
            b.e.wire.borrow_mut().clear();
            for _ in 0..5000 {
                assert!(b.round(&act).unwrap());
                wire_hash(&mut h, &b.e.wire.borrow());
                b.e.wire.borrow_mut().clear();
            }
        }
        assert_eq!(h, 0x186c40439fb983ab, "base wire fingerprint over 5000 rounds at each concurrency");
    }

    #[derive(Default)]
    struct ProofEngine { hash: std::cell::Cell<u64>, steps: std::cell::Cell<u64> }
    impl Engine for ProofEngine {
        fn run(&self, s: &StepBuf, out: &mut [i32]) -> Res<()> {
            let mut h = self.hash.get(); wire_hash(&mut h, std::slice::from_ref(s));
            self.hash.set(h); self.steps.set(self.steps.get() + 1);
            Quiet.run(s, out)
        }
        fn has_round(&self) -> bool { false }
        fn round(&self, _: i32, _: i64, _: i32, _: i32, _: i32) -> Res<()> { Ok(()) }
        fn has_prompt(&self) -> bool { false }
        fn prompt(&self, _: i32, _: i32, _: i32) -> Res<()> { Ok(()) }
        fn has_emit(&self) -> bool { false }
        fn emit(&self, _: i32, _: &[i32], _: i32) -> Res<bool> { Ok(false) }
        fn has_dfl(&self) -> bool { true }
        fn dfl(&self, r: &DflReq) -> Res<DflDrafts> { Quiet.dfl(r) }
        fn has_dfl_start(&self) -> bool { true }
        fn dfl_start(&self, _: i32) -> Res<i32> { Ok(0) }
        fn has_lp(&self) -> bool { true }
        fn lp(&self, row: i32) -> Res<f32> { Quiet.lp(row) }
    }

    fn shared_fixture(n: usize, rows: i32) -> (Batch<ProofEngine>, Vec<i32>) {
        let prompt: Vec<i32> = (0..8).map(|p| target(p - 1)).collect();
        let mut b = Batch::new(3, rows, n, false, false, Cost::default(), ProofEngine::default());
        b.set_waterfill(true, 0.0).unwrap();
        let act: Vec<i32> = (0..n as i32).rev().collect();
        b.admit(&act, &vec![session(&prompt, 100_000); n]).unwrap();
        (b, act)
    }

    fn utility(b: &Batch<ProofEngine>, act: &[i32], kq: &[i32; MAX_SLOTS], p: &[[f64; DFL_B]; MAX_SLOTS]) -> f64 {
        let mut e = act.len() as f64;
        let mut m = act.len() as i32;
        let mut depth = 1;
        for &q in act {
            let q = q as usize;
            let mut reach = 1.0;
            for j in 1..=kq[q] as usize { reach *= p[q][j]; e += reach; }
            m += kq[q]; depth = depth.max(kq[q].min(b.k));
        }
        e / (b.shared_verify_ms(m) + b.draft_chain_ms(act, depth))
    }

    #[test]
    fn shared_waterfill_asymmetric_utility_and_caps() {
        for n in [2, 4, 8] {
            let (mut b, act) = shared_fixture(n, (4 * n) as i32);
            let mut p = [[0.15; DFL_B]; MAX_SLOTS];
            p[0] = [if n == 8 { 0.97 } else { 0.92 }; DFL_B];
            let mut avail = [3; MAX_SLOTS];
            let mut got = [0; MAX_SLOTS];
            let rate = b.kwaterfill(&act, &p, &avail, &mut got);
            assert_eq!(got[0], 3);
            assert!(act.iter().filter(|&&q| q != 0).all(|&q| got[q as usize] < 3));
            let uniform = [3; MAX_SLOTS];
            b.ks.b.mode = 1;
            b.ks.b.tau = vec![[0.0, 0.6, 0.88, 0.95, 0.0, 0.0, 0.0, 0.0]; n + 1];
            for &q in &act { b.st[q as usize].dlm.fill((p[q as usize][1] as f32).ln()); }
            let mut threshold = [0; MAX_SLOTS];
            b.kshared(&act, 3, false, &mut threshold);
            assert!(rate > utility(&b, &act, &uniform, &p));
            assert!(rate > utility(&b, &act, &threshold, &p));
            println!("estimated c={n}: uniform {:.9}, threshold {:.9}, waterfill {rate:.9}",
                utility(&b, &act, &uniform, &p), utility(&b, &act, &threshold, &p));
            let m = act.iter().map(|&q| got[q as usize] + 1).sum::<i32>();
            assert!(m >= n as i32 && m <= b.max_rows);
            // Unequal available pools must not be clamped to the poorest session.
            avail[1] = 0;
            b.kwaterfill(&act, &p, &avail, &mut got);
            assert_eq!((got[0], got[1]), (3, 0));
            b.max_rows = n as i32 + 2;
            b.kwaterfill(&act, &p, &avail, &mut got);
            assert!(act.iter().map(|&q| got[q as usize] + 1).sum::<i32>() <= b.max_rows);
        }
    }

    #[test]
    fn shared_waterfill_ties_floor_margin_and_chain_recovery() {
        let (mut b, _) = shared_fixture(4, 16);
        let act = [3, 1, 2, 0];
        let p = [[0.9; DFL_B]; MAX_SLOTS];
        let mut got = [0; MAX_SLOTS];
        b.max_rows = 5;
        b.kwaterfill(&act, &p, &[3; MAX_SLOTS], &mut got);
        assert_eq!(got, { let mut v = [0; MAX_SLOTS]; v[3] = 1; v });
        b.max_rows = 16;
        b.ks.b.kmin = 1;
        let mut available = [3; MAX_SLOTS]; available[2] = 0;
        b.kwaterfill(&act, &[[0.0; DFL_B]; MAX_SLOTS], &available, &mut got);
        assert_eq!((got[0], got[1], got[2], got[3]), (1, 1, 0, 1));
        b.ks.b.kmin = 0;
        b.wf_margin = 100.0;
        b.kwaterfill(&act, &p, &available, &mut got);
        assert_eq!(got, [0; MAX_SLOTS]);
        b.wf_margin = 0.0;
        b.wf_lp = [[0.15f32.ln(); DFL_B]; MAX_SLOTS];
        assert_eq!(b.shared_chain_depth(&act), 1);
        b.wf_lp[0] = [0.99f32.ln(); DFL_B];
        for q in 0..4 { b.st[q].k = 1; }
        assert_eq!(b.shared_chain_depth(&act), 3);
    }

    #[test]
    fn local_logging_never_changes_replica_steps() {
        for (waterfill, n) in [(false, 1), (false, 2), (true, 1), (true, 2)] {
            let act: Vec<i32> = (0..n).collect();
            let cost = Cost { flash: n == 1, ..Cost::default() };
            let prompt: Vec<i32> = (0..8).map(|p| target(p - 1)).collect();
            let mut a = Batch::new(3, 32, 8, false, false, cost, ProofEngine::default());
            let mut b = Batch::new(3, 32, 8, false, false, cost, ProofEngine::default());
            for x in [&mut a, &mut b] {
                x.set_waterfill(waterfill, 0.0).unwrap();
                x.set_adapt(true);
            }
            a.ks.log = true;
            for x in [&mut a, &mut b] {
                x.admit(&act, &vec![session(&prompt, 100_000); n as usize]).unwrap();
            }
            for _ in 0..32 {
                a.round(&act).unwrap(); b.round(&act).unwrap();
                assert_eq!(a.sm, b.sm, "logging MAIN, waterfill={waterfill}");
                assert_eq!(a.sd, b.sd, "logging DRAFT, waterfill={waterfill}");
                assert_eq!(a.sc, b.sc, "logging CHAIN, waterfill={waterfill}");
                assert_eq!(a.e.hash.get(), b.e.hash.get());
            }
        }
    }

    #[test]
    fn shared_waterfill_solo_is_untouched() {
        for dfl in [false, true] {
            let prompt: Vec<i32> = (0..8).map(|p| target(p - 1)).collect();
            let mut a = Batch::new(3, 32, 8, false, false, Cost::default(), Quiet);
            let mut b = Batch::new(3, 32, 8, false, false, Cost::default(), Quiet);
            b.set_waterfill(true, 0.0).unwrap();
            let mut ss = session(&prompt, 100_000); ss.dflash = dfl;
            for x in [&mut a, &mut b] {
                x.set_adapt(true);
                x.admit(&[0], &[ss]).unwrap();
            }
            for i in 0..5000 {
                assert_eq!(a.round(&[0]).unwrap(), b.round(&[0]).unwrap());
                assert_eq!(a.sm, b.sm, "solo MAIN {i}");
                assert_eq!(a.sd, b.sd, "solo DRAFT {i}");
                assert_eq!(a.sc, b.sc, "solo CHAIN {i}");
            }
            assert_eq!(a.result(0), b.result(0));
        }
    }

    #[test]
    fn shared_only_ngram_keeps_legacy_solo_steps() {
        let prompt: Vec<i32> = (0..8).map(|p| target(p - 1)).collect();
        let mut a = Batch::new(3, 32, 8, false, false, Cost::default(), ProofEngine::default());
        let mut b = Batch::new(3, 32, 8, false, false, Cost::default(), ProofEngine::default());
        b.set_waterfill(true, 0.0).unwrap();
        b.wf_ng_shared_only = true;
        let mut t = NgramTable { ns: vec![1], ..NgramTable::default() };
        for pos in 0..997 { t.t.insert(NgramTable::key(&[target(pos - 1)]), (target(pos), 0.999)); }
        b.ngram(NgramSrc { t: Some(t), kmax: 7, ..NgramSrc::default() }).unwrap();
        let mut ss = session(&prompt, 100_000); ss.dflash = true;
        for x in [&mut a, &mut b] { x.admit(&[0], &[ss]).unwrap(); }
        for _ in 0..1000 {
            a.round(&[0]).unwrap(); b.round(&[0]).unwrap();
            assert_eq!(a.e.hash.get(), b.e.hash.get());
        }
        assert_eq!(b.stats[0].ngram_rounds, 0);
        let mut tok = [[0; DFL_B]; MAX_SLOTS];
        let mut prob = [[0.0; DFL_B]; MAX_SLOTS];
        let mut avail = [0; MAX_SLOTS];
        let mut ng = [[false; DFL_B]; MAX_SLOTS];
        b.shared_pool(&[0], &mut tok, &mut prob, &mut avail, &mut ng);
        assert_eq!(avail[0], 7); // table remains available to shared allocation
    }

    #[test]
    fn flash_shared_only_waterfill_keeps_solo_dflash_kstop_mode2_steps() {
        let prompt: Vec<i32> = (0..8).map(|p| target(p - 1)).collect();
        let make = |wf: bool, shared_only: bool, lp: bool| {
            let mut b = Batch::new(3, 32, 8, false, false, Cost::default(), Fake { lp, dfl: true, ..Fake::default() });
            let mut sl = SpecLen { on: true, ..SpecLen::default() };
            sl.set_levels(&[1, 2, 3, 4, 5, 6, 7]);
            b.dflash(7, sl);
            let mut sel = DSel { on: true, ..DSel::default() };
            sel.tab.v = [0.0, 40.0, 44.0, 48.0, 52.0, 56.0, 60.0, 64.0, 68.0];
            sel.tab.d = 1000.0; // make MTP win drafter choice naturally so solo rounds run kmore/kverify(mode=2)
            sel.tab.m = 2.0;
            sel.tab.e = 2.0;
            sel.tab.r = 0.95;
            b.dsel(sel);
            let mut ks = KStop::default();
            ks.mode = 2;
            ks.kmax = 3;
            b.kstop(ks);
            let mut ss = session(&prompt, 100_000);
            ss.dflash = true;
            b.admit(&[0], &[ss]).unwrap();
            b.st[0].warm = 1_000_000; // GR8_DFL_REUSE warm-up switches DFlash2 session onto MTP after round 0
            // Seed bucketed conditional discrepancies after admit so real lp (-1.0) vs NaN yields distinct mode-2 choices unless masked.
            for _ in 0..80 {
                b.sel.m.observe(3, 0, Some(&[0.0, -1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0]), 0.0);
                b.sel.m.observe(3, 3, Some(&[0.0, -0.01, -0.01, -0.01, 0.0, 0.0, 0.0, 0.0]), 0.0);
            }
            if wf {
                b.set_waterfill(true, 0.0).unwrap();
                b.wf_ng_shared_only = shared_only;
            }
            b.e.wire.borrow_mut().clear();
            b
        };
        let mut base_flash = make(false, false, false);
        let mut wf_flash = make(true, true, true);
        let mut wf_glm = make(true, false, true);
        let mut glm_differs = false;
        for r in 0..500 {
            assert_eq!(base_flash.round(&[0]).unwrap(), wf_flash.round(&[0]).unwrap(), "round {r}");
            assert_eq!(*base_flash.e.wire.borrow(), *wf_flash.e.wire.borrow(), "wire round {r}");
            let _ = wf_glm.round(&[0]).unwrap();
            glm_differs |= *base_flash.e.wire.borrow() != *wf_glm.e.wire.borrow();
            base_flash.e.wire.borrow_mut().clear();
            wf_flash.e.wire.borrow_mut().clear();
            wf_glm.e.wire.borrow_mut().clear();
        }
        assert!(glm_differs, "negative control: unmasked lp changes mode-2 solo MTP choices");
        assert!(wf_flash.stats[0].mtp_rounds > 0);
        assert_eq!(wf_flash.wf_lp[0][1], -1.0); // shared waterfill confidence stays populated
    }

    #[test]
    fn shared_waterfill_10000_round_replicas_and_zero_allocations() {
        for n in [2, 4, 8] {
            let (mut a, mut act) = shared_fixture(n, 32);
            let (mut b, _) = shared_fixture(n, 32);
            for batch in [&mut a, &mut b] {
                batch.ks.b.explore = 7;
                batch.ks.b.mode = 1;
                // Poison threshold settings: WF must not accidentally take the old explore/threshold path.
                batch.ks.b.tau = vec![[1.0; 8]; n + 1];
            }
            counting::ALLOCS.with(|v| v.set(0));
            counting::COUNTING.with(|v| v.set(true));
            for i in 0..10_000 {
                act.rotate_left(1);
                // Equal and asymmetric head confidences, rejection and changing contexts.
                for &q in &act {
                    for batch in [&mut a, &mut b] {
                        batch.wf_lp[q as usize].fill(if (i + q) % 3 == 0 { -0.02 } else { -2.0 });
                        if i % 11 == 0 { batch.st[q as usize].d[1] = -1; }
                    }
                }
                assert_eq!(a.round(&act).unwrap(), b.round(&act).unwrap());
                assert_eq!(a.sm, b.sm);
                assert_eq!(a.sd, b.sd);
                assert_eq!(a.sc, b.sc);
                assert_eq!(a.e.hash.get(), b.e.hash.get(), "every wire field including intermediate chains");
                assert_eq!(a.e.steps.get(), b.e.steps.get());
                for &q in &act { assert_eq!(a.st[q as usize].k, b.st[q as usize].k); }
            }
            counting::COUNTING.with(|v| v.set(false));
            assert_eq!(counting::ALLOCS.with(|v| v.get()), 0, "c={n}");
            for q in 0..n { assert_eq!(a.result(q as i32), b.result(q as i32)); }
        }
    }

    #[test]
    fn shared_waterfill_ngram_tail_is_coherent_and_allocation_free() {
        let (mut b, act) = shared_fixture(4, 32);
        let mut t = NgramTable { ns: vec![1], ..NgramTable::default() };
        // A deterministic cyclic continuation covers every round, including seven-token tails.
        for pos in 0..997 { t.t.insert(NgramTable::key(&[target(pos - 1)]), (target(pos), 0.999)); }
        b.ngram(NgramSrc { t: Some(t), kmax: 7, ..NgramSrc::default() }).unwrap();
        let mut tok = [[0; DFL_B]; MAX_SLOTS];
        let mut p = [[0.0; DFL_B]; MAX_SLOTS];
        let mut avail = [0; MAX_SLOTS];
        let mut ng = [[false; DFL_B]; MAX_SLOTS];
        b.shared_pool(&act, &mut tok, &mut p, &mut avail, &mut ng);
        assert_eq!(avail[0], 7);
        for j in 1..8 { assert_eq!(tok[0][j], target(b.st[0].base() + j as i32 - 1)); }
        counting::ALLOCS.with(|v| v.set(0));
        counting::COUNTING.with(|v| v.set(true));
        for _ in 0..1000 { b.round(&act).unwrap(); }
        counting::COUNTING.with(|v| v.set(false));
        assert_eq!(counting::ALLOCS.with(|v| v.get()), 0);
        assert!(b.stats[0].ngram_drafted > 3 * 1000);
        assert_eq!(b.stats[0].ngram_drafted, b.stats[0].ngram_acc);
        assert!(b.sm.rows.iter().any(|&r| r > 4));
    }

    #[test]
    fn a_round_is_one_main_one_draft_and_the_chain() {
        let prompt: Vec<i32> = (0..8).map(|p| target(p - 1)).collect();
        let mut b = Batch::new(3, 32, 8, false, false, Cost::default(), Fake::default());
        b.admit(&[2], &[session(&prompt, 12)]).unwrap();
        // the prompt tail's main step and first-form draft, then the chain to K drafts
        assert_eq!(*b.e.steps.borrow(), vec![(MAIN, 1, 1), (DRAFT, 1, 1), (CHAIN, 1, 1), (CHAIN, 1, 1)]);
        b.e.steps.borrow_mut().clear();
        assert!(b.round(&[0, 2]).unwrap());
        // every draft is right: verify K + 1 rows, draft the a + 1 = 4 accepted rows, chain K - 1
        assert_eq!(*b.e.steps.borrow(), vec![(MAIN, 4, 5), (DRAFT, 4, 5), (CHAIN, 1, 1), (CHAIN, 1, 1)]);
        assert_eq!(b.length(2), 8 + 1 + 4);
        while b.round(&[2]).unwrap() {}
        let want: Vec<i32> = (7..19).map(target).collect();
        assert_eq!(b.result(2), &want[..]);
        assert!(b.finished(2) && !b.active(2));
        assert_eq!(b.stats[2].acc[3], b.stats[2].rounds);
        assert!(!b.round(&[2]).unwrap());
    }

    #[test]
    fn refusals_leave_a_message() {
        let prompt = [1, 2, 3];
        let mut b = Batch::new(3, 4, 8, false, false, Cost::default(), Fake::default());
        assert_eq!(
            b.admit(&[9], &[session(&prompt, 4)]),
            Err(Stop::Refused("s2: admit: slot 9 is out of range or in use".into()))
        );
        b.admit(&[0], &[session(&prompt, 4)]).unwrap();
        b.admit(&[1], &[session(&prompt, 4)]).unwrap();
        assert_eq!(b.round(&[0, 1]), Err(Stop::Refused("s2: 2 sessions need 8 rows > max rows 4".into())));
    }

    #[test]
    fn an_insert_at_the_last_token_drafts_past_the_reply() {
        // the rule fires exactly at n_gen: nothing is inserted, and the verify's draft step reads one token past the
        // committed ones: 0 here. The C++ planner read past its vector
        let prompt: Vec<i32> = (0..4).map(|p| target(p - 1)).collect();
        let mut b = Batch::new(3, 32, 8, false, false, Cost::default(), Fake::default());
        let mut s = session(&prompt, 3);
        s.ins_after = 3;
        s.ins_tokens = &[5, 6];
        b.admit(&[0], &[s]).unwrap();
        assert!(b.round(&[0]).unwrap());
        assert_eq!(b.result(0).len(), 3);
        assert_eq!(b.stats[0].inserted, 0);
    }

    /// counts the heap allocations of the thread that set COUNTING
    pub(crate) mod counting {
        use std::alloc::{GlobalAlloc, Layout, System};
        use std::cell::Cell;
        thread_local! {
            pub static COUNTING: Cell<bool> = const { Cell::new(false) };
            pub static ALLOCS: Cell<u64> = const { Cell::new(0) };
        }
        pub struct Counter;
        unsafe impl GlobalAlloc for Counter {
            unsafe fn alloc(&self, l: Layout) -> *mut u8 {
                if COUNTING.with(|c| c.get()) {
                    ALLOCS.with(|a| a.set(a.get() + 1));
                }
                System.alloc(l)
            }
            unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
                System.dealloc(p, l)
            }
        }
        #[global_allocator]
        static A: Counter = Counter;
    }

    /// an engine that allocates nothing: every MTP draft right
    struct Quiet;
    impl Engine for Quiet {
        fn run(&self, s: &StepBuf, out: &mut [i32]) -> Res<()> {
            for (o, r) in out.iter_mut().zip(&s.r) {
                *o = target(if s.kind == MAIN { r.pos } else { r.spos - 1 });
            }
            Ok(())
        }
        fn has_round(&self) -> bool {
            false
        }
        fn round(&self, _: i32, _: i64, _: i32, _: i32, _: i32) -> Res<()> {
            Ok(())
        }
        fn has_prompt(&self) -> bool {
            false
        }
        fn prompt(&self, _: i32, _: i32, _: i32) -> Res<()> {
            Ok(())
        }
        fn has_emit(&self) -> bool {
            false
        }
        fn emit(&self, _: i32, _: &[i32], _: i32) -> Res<bool> {
            Ok(false)
        }
        fn has_dfl(&self) -> bool {
            true
        }
        fn dfl(&self, r: &DflReq) -> Res<DflDrafts> {
            let mut d = DflDrafts::default();
            for j in 1..DFL_B {
                d.tok[j] = target(r.pos0 + r.rows + j as i32 - 1);
                d.lp[j] = -0.1;
            }
            Ok(d)
        }
        fn has_dfl_start(&self) -> bool {
            true
        }
        fn dfl_start(&self, _: i32) -> Res<i32> {
            Ok(0)
        }
        fn has_lp(&self) -> bool {
            true
        }
        fn lp(&self, _: i32) -> Res<f32> {
            Ok(-0.1)
        }
    }

    #[test]
    fn rounds_do_not_allocate() {
        let prompt: Vec<i32> = (0..8).map(|p| target(p - 1)).collect();
        let mut b = Batch::new(3, 32, 8, false, false, Cost::default(), Quiet);
        b.set_adapt(true);
        let ss = [session(&prompt, 100_000), session(&prompt, 100_000), session(&prompt, 100_000)];
        b.admit(&[0, 3, 5], &ss).unwrap();
        for q in [0, 3, 5] {
            b.st[q].tokens.reserve(100_000); // the committed tokens grow by doubling: leave that out
        }
        let order = [0, 3, 5];
        for _ in 0..50 {
            b.round(&order).unwrap(); // the step buffers reach their size (the adaptive count widens rounds as it learns)
        }
        counting::ALLOCS.with(|a| a.set(0));
        counting::COUNTING.with(|c| c.set(true));
        for _ in 0..500 {
            b.round(&order).unwrap();
        }
        counting::COUNTING.with(|c| c.set(false));
        assert_eq!(counting::ALLOCS.with(|a| a.get()), 0);
        assert_eq!(b.stats[3].rounds, 550);
    }

    struct TandemEngine {
        dfl_ok: i32,
        dsp_ok: i32,
        mtp_ok: i32,
        has_dfl_flag: bool,
        dsp_queries: std::cell::Cell<i32>,
        dfl_queries: std::cell::Cell<i32>,
    }

    impl Engine for TandemEngine {
        fn run(&self, s: &StepBuf, out: &mut [i32]) -> Res<()> {
            for (o, r) in out.iter_mut().zip(&s.r) {
                if s.kind == MAIN {
                    *o = target(r.pos);
                } else {
                    let step_idx = if s.kind == DRAFT { 1 } else { 2 };
                    *o = if step_idx <= self.mtp_ok { target(r.spos - 1) } else { -7 };
                }
            }
            Ok(())
        }
        fn has_round(&self) -> bool { false }
        fn round(&self, _: i32, _: i64, _: i32, _: i32, _: i32) -> Res<()> { Ok(()) }
        fn has_prompt(&self) -> bool { false }
        fn prompt(&self, _: i32, _: i32, _: i32) -> Res<()> { Ok(()) }
        fn has_emit(&self) -> bool { false }
        fn emit(&self, _: i32, _: &[i32], _: i32) -> Res<bool> { Ok(false) }
        fn has_dfl(&self) -> bool { self.has_dfl_flag }
        fn dfl(&self, r: &DflReq) -> Res<DflDrafts> {
            let mut d = DflDrafts::default();
            if r.query {
                self.dfl_queries.set(self.dfl_queries.get() + 1);
                for j in 1..DFL_B {
                    d.tok[j] = if (j as i32) <= self.dfl_ok { target(r.pos0 + r.rows + j as i32 - 1) } else { -9 };
                    d.lp[j] = if (j as i32) <= self.dfl_ok { -0.05 } else { -1.5 };
                }
            }
            Ok(d)
        }
        fn has_dfl_start(&self) -> bool { self.has_dfl_flag }
        fn dfl_start(&self, _: i32) -> Res<i32> { Ok(0) }
        fn has_lp(&self) -> bool { true }
        fn lp(&self, _: i32) -> Res<f32> { Ok(-0.1) }
        fn has_dsp(&self) -> bool { true }
        fn dsp(&self, r: &DflReq) -> Res<DspDrafts> {
            let mut d = DspDrafts::default();
            if r.query {
                self.dsp_queries.set(self.dsp_queries.get() + 1);
                for j in 1..DSP_B {
                    d.tok[j] = if (j as i32) <= self.dsp_ok { target(r.pos0 + r.rows + j as i32 - 1) } else { -11 };
                    d.lp[j] = if (j as i32) <= self.dsp_ok { -0.02 } else { -2.0 };
                }
            }
            Ok(d)
        }
        fn has_dsp_start(&self) -> bool { true }
        fn dsp_start(&self, _: i32) -> Res<i32> { Ok(0) }
    }

    #[test]
    fn tandem_dsel_switches_to_dspine_on_code_and_zero_allocs() {
        let prompt: Vec<i32> = (0..8).map(|p| target(p - 1)).collect();
        let eng = TandemEngine { dfl_ok: 4, dsp_ok: 11, mtp_ok: 1, has_dfl_flag: true, dsp_queries: 0.into(), dfl_queries: 0.into() };
        let mut b = Batch::new(2, 32, 8, false, false, Cost::default(), eng);
        let mut dsl = SpecLen { on: true, ..SpecLen::default() };
        dsl.set_levels(&[1, 2, 3, 4, 5, 6, 7]);
        b.dflash(7, dsl);
        let mut sel = DSel { on: true, dwell: 4, margin: 0.10, probe: 4, model: 1, ..DSel::default() };
        sel.tab.v = [0.0, 43.0, 52.4, 60.4, 68.4, 76.1, 83.7, 91.1, 97.4];
        sel.tab.d = 9.0; sel.tab.m = 6.0; sel.tab.e = 2.1; sel.tab.p = 5.0; sel.tab.r = 0.95;
        b.dsel(sel);
        let mut cfg = CDspCfg { on: true, kv: 15, adaptive: true, draft_round: 10.0, age_r: 0.95, start_cand: CAND_DFL, ..CDspCfg::default() };
        cfg.n_levels = 7;
        cfg.levels[..7].copy_from_slice(&[2, 4, 6, 8, 10, 12, 15]);
        b.dspine(&cfg);

        let mut ss = session(&prompt, 50_000);
        ss.dflash = true;
        b.admit(&[0], &[ss]).unwrap();
        b.st[0].tokens.reserve(50_000);
        for _ in 0..40 {
            assert!(b.round(&[0]).unwrap());
        }
        let ds = b.dsp_stats(0);
        assert_eq!(ds.cand, CAND_DSP, "DSel should switch from DFlash2 to DSpine B=16 when DSpine accepts 11 vs DFlash2 4");
        assert!(ds.dsp_rounds >= 25, "expected sustained DSpine rounds, got {}", ds.dsp_rounds);
        assert!(b.stats[0].dfl_rounds >= 4, "expected initial DFlash2 dwell rounds");
        let out = b.result(0);
        for (i, &t) in out.iter().enumerate() {
            assert_eq!(t, target(prompt.len() as i32 - 1 + i as i32), "token mismatch at {i}");
        }
        counting::ALLOCS.with(|a| a.set(0));
        counting::COUNTING.with(|c| c.set(true));
        for _ in 0..50 {
            b.round(&[0]).unwrap();
        }
        counting::COUNTING.with(|c| c.set(false));
        assert_eq!(counting::ALLOCS.with(|a| a.get()), 0, "tandem rounds must not allocate");
        b.demote().unwrap();
        assert!(!b.st[0].dfl);
        assert!(b.round(&[0]).unwrap());
    }

    #[test]
    fn tandem_dsel_stays_on_dflash2_or_mtp_when_dspine_weaker() {
        let prompt: Vec<i32> = (0..8).map(|p| target(p - 1)).collect();
        let eng = TandemEngine { dfl_ok: 5, dsp_ok: 2, mtp_ok: 1, has_dfl_flag: true, dsp_queries: 0.into(), dfl_queries: 0.into() };
        let mut b = Batch::new(2, 32, 8, false, false, Cost::default(), eng);
        let mut dsl = SpecLen { on: true, ..SpecLen::default() };
        dsl.set_levels(&[1, 2, 3, 4, 5, 6, 7]);
        b.dflash(7, dsl);
        let mut sel = DSel { on: true, dwell: 4, margin: 0.10, probe: 4, model: 1, ..DSel::default() };
        sel.tab.v = [0.0, 43.0, 52.4, 60.4, 68.4, 76.1, 83.7, 91.1, 97.4];
        sel.tab.d = 9.0; sel.tab.m = 6.0; sel.tab.e = 2.1; sel.tab.p = 5.0; sel.tab.r = 0.95;
        b.dsel(sel);
        let cfg = CDspCfg { on: true, kv: 15, adaptive: true, draft_round: 10.0, age_r: 0.95, start_cand: CAND_DFL, ..CDspCfg::default() };
        b.dspine(&cfg);

        let mut ss = session(&prompt, 5000);
        ss.dflash = true;
        b.admit(&[0], &[ss]).unwrap();
        for _ in 0..30 {
            assert!(b.round(&[0]).unwrap());
        }
        assert_eq!(b.dsp_stats(0).cand, CAND_DFL, "DSel must keep DFlash2 when DSpine is weaker");
        assert_eq!(b.dsp_stats(0).dsp_rounds, 0, "DSpine must not steal rounds when weaker");

        let eng2 = TandemEngine { dfl_ok: 0, dsp_ok: 9, mtp_ok: 1, has_dfl_flag: false, dsp_queries: 0.into(), dfl_queries: 0.into() };
        let mut b2 = Batch::new(2, 32, 8, false, false, Cost::default(), eng2);
        b2.dsel(sel);
        b2.dspine(&CDspCfg { on: true, kv: 15, adaptive: true, draft_round: 9.0, age_r: 0.95, start_cand: 0, ..CDspCfg::default() });
        b2.admit(&[0], &[ss]).unwrap();
        for _ in 0..20 {
            assert!(b2.round(&[0]).unwrap());
        }
        assert_eq!(b2.dsp_stats(0).cand, CAND_DSP);
        assert_eq!(b2.dsp_stats(0).dsp_rounds, 20);
    }

    #[test]
    fn tandem_dsel_switches_back_and_forth_across_regimes() {
        let prompt: Vec<i32> = (0..8).map(|p| target(p - 1)).collect();
        struct DynEng {
            dfl_ok: std::cell::Cell<i32>,
            dsp_ok: std::cell::Cell<i32>,
        }
        impl Engine for DynEng {
            fn run(&self, s: &StepBuf, out: &mut [i32]) -> Res<()> {
                for (o, r) in out.iter_mut().zip(&s.r) {
                    *o = if s.kind == MAIN { target(r.pos) } else { -7 };
                }
                Ok(())
            }
            fn has_round(&self) -> bool { false }
            fn round(&self, _: i32, _: i64, _: i32, _: i32, _: i32) -> Res<()> { Ok(()) }
            fn has_prompt(&self) -> bool { false }
            fn prompt(&self, _: i32, _: i32, _: i32) -> Res<()> { Ok(()) }
            fn has_emit(&self) -> bool { false }
            fn emit(&self, _: i32, _: &[i32], _: i32) -> Res<bool> { Ok(false) }
            fn has_dfl(&self) -> bool { true }
            fn dfl(&self, r: &DflReq) -> Res<DflDrafts> {
                let mut d = DflDrafts::default();
                let ok = self.dfl_ok.get();
                if r.query {
                    for j in 1..DFL_B {
                        d.tok[j] = if (j as i32) <= ok { target(r.pos0 + r.rows + j as i32 - 1) } else { -9 };
                        d.lp[j] = if (j as i32) <= ok { -0.05 } else { -1.5 };
                    }
                }
                Ok(d)
            }
            fn has_dfl_start(&self) -> bool { true }
            fn dfl_start(&self, _: i32) -> Res<i32> { Ok(0) }
            fn has_lp(&self) -> bool { true }
            fn lp(&self, _: i32) -> Res<f32> { Ok(-1.5) }
            fn has_dsp(&self) -> bool { true }
            fn dsp(&self, r: &DflReq) -> Res<DspDrafts> {
                let mut d = DspDrafts::default();
                let ok = self.dsp_ok.get();
                if r.query {
                    for j in 1..DSP_B {
                        d.tok[j] = if (j as i32) <= ok { target(r.pos0 + r.rows + j as i32 - 1) } else { -11 };
                        d.lp[j] = if (j as i32) <= ok { -0.02 } else { -2.0 };
                    }
                }
                Ok(d)
            }
            fn has_dsp_start(&self) -> bool { true }
            fn dsp_start(&self, _: i32) -> Res<i32> { Ok(0) }
        }
        let eng = DynEng { dfl_ok: 5.into(), dsp_ok: 2.into() };
        let mut b = Batch::new(2, 32, 8, false, false, Cost::default(), eng);
        let mut dsl = SpecLen { on: true, ..SpecLen::default() };
        dsl.set_levels(&[1, 2, 3, 4, 5, 6, 7]);
        b.dflash(7, dsl);
        let mut sel = DSel { on: true, dwell: 4, margin: 0.10, probe: 3, model: 1, ..DSel::default() };
        sel.tab.v = [0.0, 43.0, 52.4, 60.4, 68.4, 76.1, 83.7, 91.1, 97.4];
        sel.tab.d = 9.0; sel.tab.m = 6.0; sel.tab.e = 2.1; sel.tab.p = 5.0; sel.tab.r = 0.95;
        b.dsel(sel);
        let mut cfg = CDspCfg { on: true, kv: 15, adaptive: true, draft_round: 10.0, age_r: 0.95, start_cand: CAND_DFL, ..CDspCfg::default() };
        cfg.n_levels = 7;
        cfg.levels[..7].copy_from_slice(&[2, 4, 6, 8, 10, 12, 15]);
        b.dspine(&cfg);

        let mut ss = session(&prompt, 50_000);
        ss.dflash = true;
        b.admit(&[0], &[ss]).unwrap();
        // Phase 1: DFlash2 wins (5 vs 2)
        for _ in 0..15 { b.round(&[0]).unwrap(); }
        assert_eq!(b.dsp_stats(0).cand, CAND_DFL);
        // Phase 2: Code block starts -> DSpine B=16 wins (12 vs 4)
        b.e.dfl_ok.set(4);
        b.e.dsp_ok.set(12);
        for _ in 0..25 { b.round(&[0]).unwrap(); }
        assert_eq!(b.dsp_stats(0).cand, CAND_DSP, "should switch DFL -> DSP in code phase");
        // Phase 3: Back to hard prose where DFlash2 wins (5 vs 1)
        b.e.dfl_ok.set(5);
        b.e.dsp_ok.set(1);
        for _ in 0..25 { b.round(&[0]).unwrap(); }
        assert_eq!(b.dsp_stats(0).cand, CAND_DFL, "should switch DSP -> DFL when prose returns");
    }

    #[test]
    fn tandem_lazy_dfl_skips_when_fast_and_wakes_when_slow() {
        struct LazyEng {
            dfl_ok: i32,
            dsp_ok: i32,
            dfl_starts: std::cell::Cell<i32>,
            dfl_calls: std::cell::Cell<i32>,
        }
        impl Engine for LazyEng {
            fn run(&self, s: &StepBuf, out: &mut [i32]) -> Res<()> {
                for (o, r) in out.iter_mut().zip(&s.r) {
                    *o = target(if s.kind == MAIN { r.pos } else { r.spos - 1 });
                }
                Ok(())
            }
            fn has_round(&self) -> bool { false }
            fn round(&self, _: i32, _: i64, _: i32, _: i32, _: i32) -> Res<()> { Ok(()) }
            fn has_prompt(&self) -> bool { false }
            fn prompt(&self, _: i32, _: i32, _: i32) -> Res<()> { Ok(()) }
            fn has_emit(&self) -> bool { false }
            fn emit(&self, _: i32, _: &[i32], _: i32) -> Res<bool> { Ok(false) }
            fn has_dfl(&self) -> bool { true }
            fn dfl(&self, r: &DflReq) -> Res<DflDrafts> {
                self.dfl_calls.set(self.dfl_calls.get() + 1);
                let mut d = DflDrafts::default();
                if r.query {
                    for j in 1..DFL_B {
                        d.tok[j] = if (j as i32) <= self.dfl_ok { target(r.pos0 + r.rows + j as i32 - 1) } else { -9 };
                        d.lp[j] = if (j as i32) <= self.dfl_ok { -0.05 } else { -1.5 };
                    }
                }
                Ok(d)
            }
            fn has_dfl_start(&self) -> bool { true }
            fn dfl_start(&self, _: i32) -> Res<i32> {
                self.dfl_starts.set(self.dfl_starts.get() + 1);
                Ok(0)
            }
            fn has_lp(&self) -> bool { false }
            fn lp(&self, _: i32) -> Res<f32> { Ok(f32::NAN) }
            fn has_dsp(&self) -> bool { true }
            fn dsp(&self, r: &DflReq) -> Res<DspDrafts> {
                let mut d = DspDrafts::default();
                if r.query {
                    for j in 1..DSP_B {
                        d.tok[j] = if (j as i32) <= self.dsp_ok { target(r.pos0 + r.rows + j as i32 - 1) } else { -11 };
                        d.lp[j] = if (j as i32) <= self.dsp_ok { -0.02 } else { -2.0 };
                    }
                }
                Ok(d)
            }
            fn has_dsp_start(&self) -> bool { true }
            fn dsp_start(&self, _: i32) -> Res<i32> { Ok(0) }
        }

        // Case 1: DSpine fast -> DFlash2 NEVER starts and NEVER runs a single query=0/1 call!
        let eng_fast = LazyEng { dfl_ok: 4, dsp_ok: 10, dfl_starts: 0.into(), dfl_calls: 0.into() };
        let mut b = Batch::new(1, 32, 4, true, true, Cost::default(), eng_fast);
        let mut dsl = SpecLen { on: true, ..SpecLen::default() };
        dsl.set_levels(&[1, 2, 3, 4, 5, 6, 7]);
        b.dflash(7, dsl);
        let mut dsel = DSel { on: true, dwell: 4, probe: 8, margin: 0.05, model: 1, ..DSel::default() };
        dsel.tab.v = [0.0, 43.0, 52.4, 60.4, 68.4, 76.1, 83.7, 91.1, 97.4];
        dsel.tab.d = 9.0; dsel.tab.m = 6.0; dsel.tab.e = 2.1; dsel.tab.p = 5.0; dsel.tab.r = 0.96;
        b.dsel(dsel);
        let cfg = CDspCfg { on: true, kv: 15, adaptive: true, draft_round: 6.0, age_r: 0.96, start_cand: CAND_DSP, lazy_dfl: true, ..CDspCfg::default() };
        b.dspine(&cfg);
        let pr = vec![5; 16];
        let mut ss = session(&pr, 300);
        ss.dflash = true;
        b.admit(&[0], &[ss]).unwrap();
        for _ in 0..25 { b.round(&[0]).unwrap(); }
        assert_eq!(b.e.dfl_starts.get(), 0, "lazy_dfl must not start DFlash2 when DSpine is fast");
        assert_eq!(b.e.dfl_calls.get(), 0, "lazy_dfl must make 0 DFlash2 calls when DSpine is fast");
        assert_eq!(b.dsp_stats(0).cand, CAND_DSP);

        // Case 2: DSpine very slow (dsp_ok=0 -> < 0.048 tok/ms) -> wakes DFlash2 and switches to CAND_DFL!
        let eng_slow = LazyEng { dfl_ok: 6, dsp_ok: 0, dfl_starts: 0.into(), dfl_calls: 0.into() };
        let mut b2 = Batch::new(1, 32, 4, true, true, Cost::default(), eng_slow);
        b2.dflash(7, dsl);
        b2.dsel(dsel);
        b2.dspine(&cfg);
        let mut ss2 = session(&pr, 300);
        ss2.dflash = true;
        b2.admit(&[0], &[ss2]).unwrap();
        for _ in 0..65 { b2.round(&[0]).unwrap(); }
        assert_eq!(b2.e.dfl_starts.get(), 1, "lazy_dfl must wake DFlash2 once when DSpine is slow");
        assert_eq!(b2.dsp_stats(0).cand, CAND_DFL, "DSel3 must switch to DFlash2 after lazy wake-up");
    }

    #[test]
    fn tandem_lazy_mtp_skips_when_solo_and_replays_exact_on_demote() {
        struct LazyMtpEng {
            dsp_ok: i32,
            draft_steps: std::cell::Cell<i32>,
            draft_rows: std::cell::RefCell<Vec<(i32, i32)>>,
            phase3_calls: std::cell::Cell<i32>,
        }
        impl Engine for LazyMtpEng {
            fn run(&self, s: &StepBuf, out: &mut [i32]) -> Res<()> {
                if s.kind == DRAFT {
                    self.draft_steps.set(self.draft_steps.get() + 1);
                    for r in &s.r {
                        self.draft_rows.borrow_mut().push((r.pos, r.tok));
                    }
                }
                for (o, r) in out.iter_mut().zip(&s.r) {
                    *o = target(if s.kind == MAIN { r.pos } else { r.spos - 1 });
                }
                Ok(())
            }
            fn has_round(&self) -> bool { false }
            fn round(&self, _: i32, _: i64, _: i32, _: i32, _: i32) -> Res<()> { Ok(()) }
            fn has_prompt(&self) -> bool { false }
            fn prompt(&self, _: i32, _: i32, _: i32) -> Res<()> { Ok(()) }
            fn has_emit(&self) -> bool { false }
            fn emit(&self, _: i32, _: &[i32], _: i32) -> Res<bool> { Ok(false) }
            fn has_dfl(&self) -> bool { true }
            fn dfl(&self, _: &DflReq) -> Res<DflDrafts> { Ok(DflDrafts::default()) }
            fn has_dfl_start(&self) -> bool { true }
            fn dfl_start(&self, _: i32) -> Res<i32> { Ok(0) }
            fn has_lp(&self) -> bool { false }
            fn lp(&self, _: i32) -> Res<f32> { Ok(f32::NAN) }
            fn has_dsp(&self) -> bool { true }
            fn dsp(&self, r: &DflReq) -> Res<DspDrafts> {
                if r.phase == 3 { self.phase3_calls.set(self.phase3_calls.get() + 1); return Ok(DspDrafts::default()); }
                if r.phase == 4 { return Ok(DspDrafts::default()); }
                let mut d = DspDrafts::default();
                if r.query {
                    for j in 1..DSP_B {
                        d.tok[j] = if (j as i32) <= self.dsp_ok { target(r.pos0 + r.rows + j as i32 - 1) } else { -11 };
                        d.lp[j] = if (j as i32) <= self.dsp_ok { -0.02 } else { -2.0 };
                    }
                }
                Ok(d)
            }
            fn has_dsp_start(&self) -> bool { true }
            fn dsp_start(&self, _: i32) -> Res<i32> { Ok(0) }
        }
        let eng = LazyMtpEng { dsp_ok: 8, draft_steps: 0.into(), draft_rows: std::cell::RefCell::new(Vec::new()), phase3_calls: 0.into() };
        let mut b = Batch::new(2, 32, 2, true, true, Cost::default(), eng);
        let mut dsl = SpecLen { on: true, ..SpecLen::default() };
        dsl.set_levels(&[1, 2, 3, 4, 5, 6, 7]);
        b.dflash(7, dsl);
        let mut dsel = DSel { on: true, dwell: 4, probe: 8, margin: 0.05, model: 1, ..DSel::default() };
        dsel.tab.v = [0.0, 43.0, 52.4, 60.4, 68.4, 76.1, 83.7, 91.1, 97.4];
        dsel.tab.d = 9.0; dsel.tab.m = 6.0; dsel.tab.e = 2.1; dsel.tab.p = 5.0; dsel.tab.r = 0.96;
        b.dsel(dsel);
        let cfg = CDspCfg { on: true, kv: 15, adaptive: true, draft_round: 5.5, age_r: 0.96, start_cand: CAND_DSP, lazy_dfl: true, lazy_mtp: true, ..CDspCfg::default() };
        b.dspine(&cfg);
        let pr = vec![5; 16];
        let mut ss = session(&pr, 300);
        ss.dflash = true;
        b.admit(&[0], &[ss]).unwrap();
        let after_admit_drafts = b.e.draft_steps.get();
        // Run 10 solo DSpine rounds -> 0 MTP DRAFT steps!
        for _ in 0..10 { b.round(&[0]).unwrap(); }
        assert_eq!(b.e.draft_steps.get(), after_admit_drafts, "lazy_mtp must skip ALL MTP DRAFT steps on solo CAND_DSP rounds");
        assert!(b.dsp_slots[0].mtp_defer_from >= 0);
        // Demote (2nd session arrives): must replay EVERY deferred row in exact ascending pos order!
        b.demote().unwrap();
        assert_eq!(b.dsp_slots[0].mtp_defer_from, -1, "demote must flush all deferred MTP rows");
        assert!(b.e.phase3_calls.get() > 0, "demote must invoke phase=3 ring copy");
        let rows = b.e.draft_rows.borrow();
        // Every pos from prompt_len-1..base must appear consecutively without gaps!
        for w in rows.windows(2) {
            assert_eq!(w[1].0, w[0].0 + 1, "replayed MTP rows must be strictly consecutive: {:?}", w);
        }
    }

    #[test]
    fn dspine_start_cand_encoding_matches_doc_and_det_debug() {
        struct SimpleEng;
        impl Engine for SimpleEng {
            fn run(&self, s: &StepBuf, out: &mut [i32]) -> Res<()> {
                for (o, r) in out.iter_mut().zip(&s.r) { *o = target(if s.kind == MAIN { r.pos } else { r.spos - 1 }); }
                Ok(())
            }
            fn has_round(&self) -> bool { false }
            fn round(&self, _: i32, _: i64, _: i32, _: i32, _: i32) -> Res<()> { Ok(()) }
            fn has_prompt(&self) -> bool { false }
            fn prompt(&self, _: i32, _: i32, _: i32) -> Res<()> { Ok(()) }
            fn has_emit(&self) -> bool { false }
            fn emit(&self, _: i32, _: &[i32], _: i32) -> Res<bool> { Ok(false) }
            fn has_dfl(&self) -> bool { true }
            fn dfl(&self, r: &DflReq) -> Res<DflDrafts> {
                let mut d = DflDrafts::default();
                for j in 1..DFL_B { d.tok[j] = target(r.pos0 + r.rows + j as i32 - 1); d.lp[j] = -0.05; }
                Ok(d)
            }
            fn has_dfl_start(&self) -> bool { true }
            fn dfl_start(&self, _: i32) -> Res<i32> { Ok(0) }
            fn has_lp(&self) -> bool { false }
            fn lp(&self, _: i32) -> Res<f32> { Ok(f32::NAN) }
            fn has_dsp(&self) -> bool { true }
            fn dsp(&self, r: &DflReq) -> Res<DspDrafts> {
                let mut d = DspDrafts::default();
                for j in 1..DSP_B { d.tok[j] = if j <= 2 { target(r.pos0 + r.rows + j as i32 - 1) } else { -7 }; d.lp[j] = -1.5; }
                Ok(d)
            }
            fn has_dsp_start(&self) -> bool { true }
            fn dsp_start(&self, _: i32) -> Res<i32> { Ok(0) }
        }
        let pr = vec![5; 16];
        for (sc, want) in [(0, CAND_DFL), (1, CAND_DFL), (2, CAND_DSP), (3, CAND_MTP)] {
            let mut b = Batch::new(2, 32, 2, false, true, Cost::default(), SimpleEng);
            b.dflash(7, SpecLen { on: true, ..SpecLen::default() });
            b.dsel(DSel { on: true, dwell: 4, probe: 8, margin: 0.05, model: 1, ..DSel::default() });
            b.dspine(&CDspCfg { on: true, kv: 7, start_cand: sc, ..CDspCfg::default() });
            let mut ss = session(&pr, 64);
            ss.dflash = true;
            b.admit(&[0], &[ss]).unwrap();
            assert_eq!(b.dsp_stats(0).cand, want, "start_cand={sc} mismatch");
        }
        let mut b = Batch::new(2, 32, 2, false, false, Cost::default(), SimpleEng);
        b.dflash(7, SpecLen { on: true, ..SpecLen::default() });
        b.dsel(DSel { on: true, dwell: 2, probe: 2, margin: 0.01, model: 1, ..DSel::default() });
        b.dspine(&CDspCfg { on: true, kv: 7, start_cand: 2, det_debug: true, ..CDspCfg::default() });
        let mut ss = session(&pr, 64);
        ss.dflash = true;
        b.admit(&[0], &[ss]).unwrap();
        for _ in 0..8 { b.round(&[0]).unwrap(); }
        let st = b.dsp_stats(0);
        assert_eq!(st.cand, CAND_DSP, "det_debug must not switch candidates");
        assert_eq!(st.dsp_drafted, st.dsp_rounds * 7, "det_debug must verify exact fixed k=7 every round");
    }

    #[test]
    fn dspine_mtp_handoff_zero_contention_and_recovery() {
        struct HandoffEng {
            dsp_ok: std::cell::Cell<i32>,
            mtp_ok: std::cell::Cell<bool>,
            dfl_starts: std::cell::Cell<i32>,
            draft_steps: std::cell::Cell<i32>,
            phase3_calls: std::cell::Cell<i32>,
        }
        impl Engine for HandoffEng {
            fn run(&self, s: &StepBuf, out: &mut [i32]) -> Res<()> {
                if s.kind == DRAFT { self.draft_steps.set(self.draft_steps.get() + 1); }
                for (o, r) in out.iter_mut().zip(&s.r) {
                    let t = target(if s.kind == MAIN { r.pos } else { r.spos - 1 });
                    *o = if s.kind == MAIN || self.mtp_ok.get() { t } else { t ^ 0x55 };
                }
                Ok(())
            }
            fn has_round(&self) -> bool { false }
            fn round(&self, _: i32, _: i64, _: i32, _: i32, _: i32) -> Res<()> { Ok(()) }
            fn has_prompt(&self) -> bool { false }
            fn prompt(&self, _: i32, _: i32, _: i32) -> Res<()> { Ok(()) }
            fn has_emit(&self) -> bool { false }
            fn emit(&self, _: i32, _: &[i32], _: i32) -> Res<bool> { Ok(false) }
            fn has_dfl(&self) -> bool { true }
            fn dfl(&self, _: &DflReq) -> Res<DflDrafts> { Ok(DflDrafts::default()) }
            fn has_dfl_start(&self) -> bool { true }
            fn dfl_start(&self, _: i32) -> Res<i32> { self.dfl_starts.set(self.dfl_starts.get() + 1); Ok(0) }
            fn has_lp(&self) -> bool { false }
            fn lp(&self, _: i32) -> Res<f32> { Ok(f32::NAN) }
            fn has_dsp(&self) -> bool { true }
            fn dsp(&self, r: &DflReq) -> Res<DspDrafts> {
                if r.phase == 3 { self.phase3_calls.set(self.phase3_calls.get() + 1); return Ok(DspDrafts::default()); }
                if r.phase == 4 { return Ok(DspDrafts::default()); }
                let mut d = DspDrafts::default();
                let ok = self.dsp_ok.get();
                if r.query {
                    for j in 1..DSP_B {
                        let t = target(r.pos0 + r.rows + j as i32 - 1);
                        d.tok[j] = if (j as i32) <= ok { t } else { t ^ 0x33 };
                        d.lp[j] = if (j as i32) <= ok { -0.05 } else { -2.5 };
                    }
                }
                Ok(d)
            }
            fn has_dsp_start(&self) -> bool { true }
            fn dsp_start(&self, _: i32) -> Res<i32> { Ok(0) }
        }

        let make_batch = |dsp_ok: i32, mtp_ok: bool, handoff: f64| {
            let eng = HandoffEng { dsp_ok: dsp_ok.into(), mtp_ok: mtp_ok.into(), dfl_starts: 0.into(), draft_steps: 0.into(), phase3_calls: 0.into() };
            let mut b = Batch::new(2, 32, 4, true, true, Cost::default(), eng);
            let mut dsl = SpecLen { on: true, ..SpecLen::default() };
            dsl.set_levels(&[1, 2, 3, 4, 5, 6, 7]);
            b.dflash(7, dsl);
            let mut dsel = DSel { on: true, dwell: 8, probe: 24, margin: 0.15, model: 1, ..DSel::default() };
            dsel.tab.v = [0.0, 43.0, 52.4, 60.4, 68.4, 76.1, 83.7, 91.1, 97.4];
            dsel.tab.d = 6.3; dsel.tab.m = 3.5; dsel.tab.e = 1.3; dsel.tab.p = 5.5; dsel.tab.r = 0.92;
            b.dsel(dsel);
            let cfg = CDspCfg { on: true, kv: 15, adaptive: true, draft_round: 6.5, age_r: 0.92, start_cand: CAND_DSP, lazy_dfl: true, lazy_mtp: true, mtp_handoff: handoff, ..CDspCfg::default() };
            b.dspine(&cfg);
            let pr = vec![5; 16];
            let mut ss = session(&pr, 600);
            ss.dflash = true;
            b.admit(&[0], &[ss]).unwrap();
            b
        };

        // 1. Fast prompt (dsp_ok=8): stays on DSpine with 0 MTP drafts, 0 DFlash2 wakes!
        let mut b_fast = make_batch(8, true, 0.0365);
        let d0 = b_fast.e.draft_steps.get();
        for _ in 0..30 { b_fast.round(&[0]).unwrap(); }
        assert_eq!(b_fast.dsp_stats(0).cand, CAND_DSP, "fast prompt must stay on DSpine");
        assert_eq!(b_fast.e.draft_steps.get(), d0, "fast prompt must run 0 MTP drafts");
        assert_eq!(b_fast.e.dfl_starts.get(), 0, "fast prompt must not wake DFlash2");

        // 2. Slow prompt (dsp_ok=1 -> 2 tok/rd, rs_raw ~0.034) with good MTP: hands off directly to MTP at rd 14, 0 DFlash2 wake!
        let mut b_slow = make_batch(1, true, 0.0365);
        for _ in 0..40 { b_slow.round(&[0]).unwrap(); }
        assert_eq!(b_slow.dsp_stats(0).cand, CAND_MTP, "slow prompt must hand off to MTP and stay on MTP");
        assert_eq!(b_slow.e.dfl_starts.get(), 0, "slow prompt must not pay 23ms DFlash2 wake");
        assert!(b_slow.e.phase3_calls.get() > 0, "handoff must replay deferred MTP rows cleanly");

        // 3. Hybrid recovery: after switching to MTP, prompt shifts to code (dsp_ok=10) -> probe_dsp switches back to DSpine!
        b_slow.e.dsp_ok.set(10);
        for _ in 0..40 { b_slow.round(&[0]).unwrap(); }
        assert_eq!(b_slow.dsp_stats(0).cand, CAND_DSP, "hybrid prompt must return to DSpine after probe_dsp sees code");

        // 4. Slow DSpine (dsp_ok=1) where MTP is EVEN WORSE (mtp_ok=false -> 1 tok/rd): bounces back to DSpine after dwell!
        let mut b_bad_mtp = make_batch(1, false, 0.0365);
        for _ in 0..35 { b_bad_mtp.round(&[0]).unwrap(); }
        assert_eq!(b_bad_mtp.dsp_stats(0).cand, CAND_DSP, "must return to DSpine when MTP is slower");
        assert!(b_bad_mtp.sel.m.rounds >= 8, "MTP was measured before returning");

        // 5. Legacy mode (mtp_handoff=0.0): preserves R2v10-clean behavior (EB keeps rs > 0.032 -> stays on DSpine).
        let mut b_off = make_batch(1, true, 0.0);
        for _ in 0..30 { b_off.round(&[0]).unwrap(); }
        assert_eq!(b_off.dsp_stats(0).cand, CAND_DSP, "mtp_handoff=0.0 must preserve exact R2v10-clean behavior");

        // 6. Scale-invariant tok/rd mode (mtp_handoff=2.45):
        //    (a) Faster engine (v1.2.0: 0.85x verify cost) with slow prompt (dsp_ok=1 -> 2.0 tok/rd < 2.45): still hands off to MTP!
        let mut b_v120_slow = make_batch(1, true, 2.45);
        for v in b_v120_slow.sel.tab.v.iter_mut() { *v *= 0.85; }
        for _ in 0..40 { b_v120_slow.round(&[0]).unwrap(); }
        assert_eq!(b_v120_slow.dsp_stats(0).cand, CAND_MTP, "tok/rd mode must still hand off slow prompt on faster v1.2.0");
        assert_eq!(b_v120_slow.e.dfl_starts.get(), 0, "tok/rd mode must not wake DFlash2");

        //    (b) Slower 32k/bit400 engine (1.6x verify cost) with medium prompt (dsp_ok=2 -> 3.0 tok/rd >= 2.45):
        //        raw tok/ms drops to ~0.030, yet scale-invariant tok/rd=3.0 >= 2.45 stays cleanly on DSpine!
        let mut b_32k_ok = make_batch(2, true, 2.45);
        for v in b_32k_ok.sel.tab.v.iter_mut() { *v *= 1.60; }
        let d0_32k = b_32k_ok.e.draft_steps.get();
        for _ in 0..30 { b_32k_ok.round(&[0]).unwrap(); }
        assert_eq!(b_32k_ok.dsp_stats(0).cand, CAND_DSP, "tok/rd mode must not false-trigger at 32k/bit400");
        assert_eq!(b_32k_ok.e.draft_steps.get(), d0_32k, "32k medium prompt must run 0 MTP drafts");
    }

    #[test]
    fn dspine_r2v20_unsynced_dfl_blocked_and_mtp_probe_recovers() {
        struct UnsyncEng {
            dsp_ok: std::cell::Cell<i32>,
            dfl_calls: std::cell::Cell<i32>,
            dsp_probes: std::cell::Cell<i32>,
        }
        impl Engine for UnsyncEng {
            fn run(&self, s: &StepBuf, out: &mut [i32]) -> Res<()> {
                for (o, r) in out.iter_mut().zip(&s.r) {
                    let next_pos = if s.kind == MAIN { r.pos + 1 } else { r.spos };
                    *o = if s.kind == MAIN { 1000 + next_pos } else { 99999 }; // bad MTP (1 tok/rd)
                }
                Ok(())
            }
            fn has_round(&self) -> bool { false }
            fn round(&self, _: i32, _: i64, _: i32, _: i32, _: i32) -> Res<()> { Ok(()) }
            fn has_prompt(&self) -> bool { false }
            fn prompt(&self, _: i32, _: i32, _: i32) -> Res<()> { Ok(()) }
            fn has_emit(&self) -> bool { false }
            fn emit(&self, _: i32, _: &[i32], _: i32) -> Res<bool> { Ok(false) }
            fn has_dfl(&self) -> bool { true }
            fn dfl(&self, _: &DflReq) -> Res<DflDrafts> { self.dfl_calls.set(self.dfl_calls.get() + 1); Ok(DflDrafts::default()) }
            fn has_dfl_start(&self) -> bool { true }
            fn dfl_start(&self, _: i32) -> Res<i32> { Ok(0) }
            fn has_lp(&self) -> bool { false }
            fn lp(&self, _: i32) -> Res<f32> { Ok(f32::NAN) }
            fn has_dsp(&self) -> bool { true }
            fn dsp(&self, r: &DflReq) -> Res<DspDrafts> {
                if r.phase == 3 || r.phase == 4 { return Ok(DspDrafts::default()); }
                let mut d = DspDrafts::default();
                if r.query {
                    self.dsp_probes.set(self.dsp_probes.get() + 1);
                    let ok = self.dsp_ok.get();
                    let base = r.pos0 + r.rows;
                    for j in 1..DSP_B {
                        d.tok[j] = if (j as i32) <= ok { 1000 + base + j as i32 } else { 88888 };
                        d.lp[j] = -0.05;
                    }
                }
                Ok(d)
            }
            fn has_dsp_start(&self) -> bool { true }
            fn dsp_start(&self, _: i32) -> Res<i32> { Ok(0) }
        }
        let eng = UnsyncEng { dsp_ok: 1.into(), dfl_calls: 0.into(), dsp_probes: 0.into() };
        let mut b = Batch::new(1, 32, 4, true, false, Cost::default(), eng);
        let mut ds = DSel::default();
        ds.on = true; ds.dwell = 8; ds.margin = 0.10; ds.probe = 24; ds.model = 1;
        ds.tab = DSelTable { v: [0.0, 30.4, 38.8, 45.8, 52.1, 57.7, 62.9, 67.7, 72.2], d: 6.3, m: 3.5, e: 1.3, p: 5.5, r: 0.92, ..DSelTable::default() };
        b.dsel(ds);
        let cfg = CDspCfg { on: true, kv: 15, adaptive: true, draft_round: 6.5, age_r: 0.92, start_cand: CAND_DSP, lazy_dfl: true, lazy_mtp: true, mtp_handoff: 2.30, mtp_probe: 8, fix_dfl_sync: 1, ..CDspCfg::default() };
        b.dspine(&cfg);
        let pr: Vec<i32> = (1..20).collect();
        let mut ss = session(&pr, 400);
        ss.dflash = true;
        b.admit(&[0], &[ss]).unwrap();
        // Run until handoff to MTP
        let mut saw_mtp = false;
        for _ in 0..35 {
            b.round(&[0]).unwrap();
            if b.dsp_stats(0).cand == CAND_MTP { saw_mtp = true; break; }
        }
        assert!(saw_mtp, "must hand off to MTP on slow 2.0 tok/rd prompt");
        // Now prompt shifts to fast code (dsp_ok=10) -> must recover to DSP well before 24 rounds, with ZERO DFL rounds!
        b.e.dsp_ok.set(10);
        let mut recovered_at = 999;
        for step in 1..=22 {
            b.round(&[0]).unwrap();
            if b.dsp_stats(0).cand == CAND_DSP { recovered_at = step; break; }
        }
        assert!(recovered_at <= 20, "mtp_probe=8 must recover well before probe=24 (got step={recovered_at})");
        assert_eq!(b.stats[0].dfl_rounds, 0, "must NEVER run unsynced DFlash2 rounds");
        assert_eq!(b.e.dfl_calls.get(), 0, "zero DFlash2 calls while !dfl_synced");
    }

    #[test]
    fn dspine_r2v20_pld_prompt_hit_and_gen32_filter() {
        struct PldEng {
            q_true: std::cell::Cell<i32>,
            q_false: std::cell::Cell<i32>,
        }
        impl Engine for PldEng {
            fn run(&self, s: &StepBuf, out: &mut [i32]) -> Res<()> {
                for (o, r) in out.iter_mut().zip(&s.r) {
                    let np = if s.kind == MAIN { r.pos + 1 } else { r.spos };
                    *o = if (56..106).contains(&np) { 100 + (np - 56) } else { 777 + (np % 17) };
                }
                Ok(())
            }
            fn has_round(&self) -> bool { false }
            fn round(&self, _: i32, _: i64, _: i32, _: i32, _: i32) -> Res<()> { Ok(()) }
            fn has_prompt(&self) -> bool { false }
            fn prompt(&self, _: i32, _: i32, _: i32) -> Res<()> { Ok(()) }
            fn has_emit(&self) -> bool { false }
            fn emit(&self, _: i32, _: &[i32], _: i32) -> Res<bool> { Ok(false) }
            fn has_dfl(&self) -> bool { false }
            fn dfl(&self, _: &DflReq) -> Res<DflDrafts> { Ok(DflDrafts::default()) }
            fn has_dfl_start(&self) -> bool { false }
            fn dfl_start(&self, _: i32) -> Res<i32> { Ok(0) }
            fn has_lp(&self) -> bool { false }
            fn lp(&self, _: i32) -> Res<f32> { Ok(f32::NAN) }
            fn has_dsp(&self) -> bool { true }
            fn dsp(&self, r: &DflReq) -> Res<DspDrafts> {
                if r.phase == 3 || r.phase == 4 { return Ok(DspDrafts::default()); }
                if r.query { self.q_true.set(self.q_true.get() + 1); } else { self.q_false.set(self.q_false.get() + 1); }
                let mut d = DspDrafts::default();
                if r.query {
                    let base = r.pos0 + r.rows;
                    for j in 1..DSP_B {
                        let p = base + j as i32;
                        d.tok[j] = if j == 1 && (56..106).contains(&p) { 100 + (p - 56) } else { 12345 + j as i32 };
                        d.lp[j] = if j == 1 { -0.05 } else { -2.0 };
                    }
                }
                Ok(d)
            }
            fn has_dsp_start(&self) -> bool { true }
            fn dsp_start(&self, _: i32) -> Res<i32> { Ok(0) }
        }
        let mut pr: Vec<i32> = (100..150).collect();
        pr.extend(999..1005);
        let eng = PldEng { q_true: 0.into(), q_false: 0.into() };
        let mut b = Batch::new(1, 32, 4, true, false, Cost::default(), eng);
        let cfg = CDspCfg { on: true, kv: 15, adaptive: true, draft_round: 6.5, age_r: 0.92, start_cand: CAND_DSP, lazy_mtp: true, pld: 16, ..CDspCfg::default() };
        b.dspine(&cfg);
        let mut ss = session(&pr, 60);
        ss.dflash = true;
        b.admit(&[0], &[ss]).unwrap();
        for _ in 0..20 {
            if !b.round(&[0]).unwrap() { break; }
        }
        let ds = b.dsp_stats(0);
        assert!(ds.pld_rounds >= 2, "expected >=2 PLD rounds on verbatim prompt copy, got {}", ds.pld_rounds);
        assert!(ds.pld_tokens >= 30, "expected >=30 PLD tokens, got {}", ds.pld_tokens);
        assert!(b.e.q_false.get() >= 2, "expected query=false ctx sync on PLD rounds");
        // Verify PldIndex enforces g_min=32 (rejects 20-tok generated repeat, accepts 32-tok generated repeat)
        let mut idx = PldIndex::default();
        let mut toks: Vec<i32> = (1..20).collect(); // prompt_len = 19
        toks.extend(500..525); // generated block 1 (25 toks)
        toks.extend(800..810);
        toks.extend(500..520); // 20-tok generated repeat (< 32)
        assert!(idx.lookup(&toks, 19, 16, 32, 15).is_none(), "20-tok generated repeat must be rejected at g_min=32");
    }

    #[test]
    fn dspine_r2v21_pld_min_ctx_and_scoped_dfl_sync() {
        struct SimpleEng;
        impl Engine for SimpleEng {
            fn run(&self, s: &StepBuf, out: &mut [i32]) -> Res<()> {
                for (o, r) in out.iter_mut().zip(&s.r) {
                    let np = if s.kind == MAIN { r.pos + 1 } else { r.spos };
                    *o = if (56..106).contains(&np) {
                        100 + (np - 56)
                    } else if (260..310).contains(&np) {
                        100 + (np - 260)
                    } else {
                        777 + (np % 17)
                    };
                }
                Ok(())
            }
            fn has_round(&self) -> bool { false }
            fn round(&self, _: i32, _: i64, _: i32, _: i32, _: i32) -> Res<()> { Ok(()) }
            fn has_prompt(&self) -> bool { false }
            fn prompt(&self, _: i32, _: i32, _: i32) -> Res<()> { Ok(()) }
            fn has_emit(&self) -> bool { false }
            fn emit(&self, _: i32, _: &[i32], _: i32) -> Res<bool> { Ok(false) }
            fn has_lp(&self) -> bool { false }
            fn lp(&self, _: i32) -> Res<f32> { Ok(0.0) }
            fn has_dfl(&self) -> bool { true }
            fn dfl(&self, _: &DflReq) -> Res<DflDrafts> { Ok(DflDrafts::default()) }
            fn has_dfl_start(&self) -> bool { true }
            fn dfl_start(&self, _: i32) -> Res<i32> { Ok(0) }
            fn has_dsp(&self) -> bool { true }
            fn dsp(&self, r: &DflReq) -> Res<DspDrafts> {
                let mut d = DspDrafts::default();
                if r.query {
                    let base = r.pos0 + r.rows;
                    for j in 1..DSP_B {
                        let p = base + j as i32;
                        d.tok[j] = if j == 1 && (56..106).contains(&p) {
                            100 + (p - 56)
                        } else if j == 1 && (260..310).contains(&p) {
                            100 + (p - 260)
                        } else {
                            12345 + j as i32
                        };
                        d.lp[j] = if j == 1 { -0.05 } else { -2.0 };
                    }
                }
                Ok(d)
            }
            fn has_dsp_start(&self) -> bool { true }
            fn dsp_start(&self, _: i32) -> Res<i32> { Ok(0) }
        }
        // 1. pld_min_ctx=256 blocks PLD on short prompt (len=56)
        let mut pr_short: Vec<i32> = (100..150).collect();
        pr_short.extend(999..1005);
        let mut b1 = Batch::new(1, 32, 4, true, false, Cost::default(), SimpleEng);
        let cfg1 = CDspCfg { on: true, kv: 15, adaptive: true, draft_round: 6.5, age_r: 0.92, start_cand: CAND_DSP, lazy_mtp: true, pld: 16, pld_min_ctx: 256, ..CDspCfg::default() };
        b1.dspine(&cfg1);
        let mut s1 = session(&pr_short, 60);
        s1.dflash = true;
        b1.admit(&[0], &[s1]).unwrap();
        for _ in 0..20 { if !b1.round(&[0]).unwrap() { break; } }
        assert_eq!(b1.dsp_stats(0).pld_rounds, 0, "pld_min_ctx=256 must block short prompt (len=56)");

        // 2. pld_min_ctx=256 allows PLD on long prompt (len=260)
        let mut pr_long: Vec<i32> = (1000..1204).collect();
        pr_long.extend(100..150);
        pr_long.extend(999..1005);
        assert_eq!(pr_long.len(), 260);
        let mut b2 = Batch::new(1, 32, 4, true, false, Cost::default(), SimpleEng);
        b2.dspine(&cfg1);
        let mut s2 = session(&pr_long, 60);
        s2.dflash = true;
        b2.admit(&[0], &[s2]).unwrap();
        for _ in 0..20 { if !b2.round(&[0]).unwrap() { break; } }
        assert!(b2.dsp_stats(0).pld_rounds >= 2, "pld_min_ctx=256 must fire on len=260 prompt, got {}", b2.dsp_stats(0).pld_rounds);
    }

    #[test]
    fn dspine_r2v25_dsel_ctx_charges_longctx_mtp_symmetrically() {
        struct DummyEng;
        impl Engine for DummyEng {
            fn run(&self, _: &StepBuf, out: &mut [i32]) -> Res<()> { out.fill(0); Ok(()) }
            fn has_round(&self) -> bool { false }
            fn round(&self, _: i32, _: i64, _: i32, _: i32, _: i32) -> Res<()> { Ok(()) }
            fn has_prompt(&self) -> bool { false }
            fn prompt(&self, _: i32, _: i32, _: i32) -> Res<()> { Ok(()) }
            fn has_emit(&self) -> bool { false }
            fn emit(&self, _: i32, _: &[i32], _: i32) -> Res<bool> { Ok(false) }
            fn has_lp(&self) -> bool { false }
            fn lp(&self, _: i32) -> Res<f32> { Ok(0.0) }
            fn has_dfl(&self) -> bool { false }
            fn dfl(&self, _: &DflReq) -> Res<DflDrafts> { Ok(DflDrafts::default()) }
            fn has_dfl_start(&self) -> bool { false }
            fn dfl_start(&self, _: i32) -> Res<i32> { Ok(0) }
            fn has_dsp(&self) -> bool { true }
            fn dsp(&self, _: &DflReq) -> Res<DspDrafts> { Ok(DspDrafts::default()) }
            fn has_dsp_start(&self) -> bool { true }
            fn dsp_start(&self, _: i32) -> Res<i32> { Ok(0) }
        }
        let mut b_off = Batch::new(1, 32, 4, true, false, Cost::default(), DummyEng);
        let mut b_on = Batch::new(1, 32, 4, true, false, Cost::default(), DummyEng);
        let mut dsel = DSel::default();
        dsel.on = true;
        dsel.model = 1;
        dsel.probe = 24;
        dsel.tab.v = [0.0, 30.4, 38.8, 45.8, 52.1, 57.7, 62.9, 67.7, 72.2];
        dsel.tab.m = 3.5;
        dsel.tab.e = 1.3;
        dsel.tab.p = 5.5;
        dsel.tab.r = 0.92;
        b_off.dsel(dsel.clone());
        b_on.dsel(dsel);
        let mut tl = DspSpecLen::default().table;
        for r in 1..=16 { tl[r] += 7.0; }
        let cfg_off = CDspCfg { on: true, kv: 15, adaptive: true, table_long: tl, mtp_probe: 10, dsel_ctx: false, ..CDspCfg::default() };
        let cfg_on = CDspCfg { dsel_ctx: true, ..cfg_off };
        b_off.dspine(&cfg_off);
        b_on.dspine(&cfg_on);
        assert!((b_off.mtp_cost_ctx(2, 2, 10000) - b_off.mtp_cost_ctx(2, 2, 0)).abs() < 1e-9);
        assert!((b_on.mtp_cost_ctx(2, 2, 10000) - b_on.mtp_cost_ctx(2, 2, 0) - 7.0).abs() < 1e-6);
        let r_off = b_off.mtp_rate_ctx(10000);
        let r_on = b_on.mtp_rate_ctx(10000);
        assert!(r_on < r_off * 0.93, "dsel_ctx=true must reflect longctx verify delta + probe=10: on={r_on} off={r_off}");
    }

    #[test]
    fn dspine_r2v25_pld_val_tier2_validates_and_rejects_mismatch() {
        struct ValEng { agree: bool }
        impl Engine for ValEng {
            fn run(&self, s: &StepBuf, out: &mut [i32]) -> Res<()> {
                for (i, r) in s.r.iter().enumerate() {
                    let p = r.pos + 1;
                    // After 260-token prompt, generate exact copy of prompt slice 100..150
                    out[i] = if p >= 260 && p < 310 { 100 + (p - 260) } else { 7777 };
                }
                Ok(())
            }
            fn has_round(&self) -> bool { false }
            fn round(&self, _: i32, _: i64, _: i32, _: i32, _: i32) -> Res<()> { Ok(()) }
            fn has_prompt(&self) -> bool { false }
            fn prompt(&self, _: i32, _: i32, _: i32) -> Res<()> { Ok(()) }
            fn has_emit(&self) -> bool { false }
            fn emit(&self, _: i32, _: &[i32], _: i32) -> Res<bool> { Ok(false) }
            fn has_lp(&self) -> bool { false }
            fn lp(&self, _: i32) -> Res<f32> { Ok(0.0) }
            fn has_dfl(&self) -> bool { true }
            fn dfl(&self, _: &DflReq) -> Res<DflDrafts> { Ok(DflDrafts::default()) }
            fn has_dfl_start(&self) -> bool { true }
            fn dfl_start(&self, _: i32) -> Res<i32> { Ok(0) }
            fn has_dsp(&self) -> bool { true }
            fn dsp(&self, r: &DflReq) -> Res<DspDrafts> {
                let mut d = DspDrafts::default();
                if r.query {
                    let base = r.pos0 + r.rows;
                    for j in 1..DSP_B {
                        let p = base + j as i32;
                        d.tok[j] = if self.agree && j == 1 && (260..310).contains(&p) {
                            100 + (p - 260)
                        } else {
                            99999 + j as i32
                        };
                        d.lp[j] = if j == 1 { -0.05 } else { -2.5 };
                    }
                }
                Ok(d)
            }
            fn has_dsp_start(&self) -> bool { true }
            fn dsp_start(&self, _: i32) -> Res<i32> { Ok(0) }
        }
        let mut pr: Vec<i32> = (1000..1204).collect();
        pr.extend(100..150);
        pr.extend(999..1005);
        assert_eq!(pr.len(), 260);
        let cfg = CDspCfg { on: true, kv: 15, adaptive: true, draft_round: 5.3, age_r: 0.92, start_cand: CAND_DSP, lazy_mtp: true, pld: 16, pld_val: 6, pld_min_ctx: 256, ..CDspCfg::default() };

        // Agreeing DSpine sd[1] triggers Tier-2 PLD after 6 matching tokens (well before Tier-1 p=16!)
        let mut b_ok = Batch::new(1, 32, 4, true, false, Cost::default(), ValEng { agree: true });
        b_ok.dspine(&cfg);
        let mut s1 = session(&pr, 40);
        s1.dflash = true;
        b_ok.admit(&[0], &[s1]).unwrap();
        for _ in 0..10 { if !b_ok.round(&[0]).unwrap() { break; } }
        assert!(b_ok.dsp_stats(0).pld_rounds >= 1, "Tier-2 PLD must fire when sd[1] matches prompt suffix");

        // Disagreeing DSpine sd[1] blocks Tier-2 PLD completely (while prompt match is < 16)
        let mut b_no = Batch::new(1, 32, 4, true, false, Cost::default(), ValEng { agree: false });
        b_no.dspine(&cfg);
        let mut s2 = session(&pr, 12);
        s2.dflash = true;
        b_no.admit(&[0], &[s2]).unwrap();
        for _ in 0..8 { if !b_no.round(&[0]).unwrap() { break; } }
        assert_eq!(b_no.dsp_stats(0).pld_rounds, 0, "Tier-2 PLD must reject when sd[1] disagrees");
    }

    #[test]
    fn dspine_r2v26_conc_c2_c3_c4_c6_c8_batched_waterfill() {
        use std::cell::RefCell;
        struct ConcEng {
            batch_calls: RefCell<Vec<(i32, i32, bool)>>,
            acc_per_sess: i32,
        }
        impl Engine for ConcEng {
            fn run(&self, s: &StepBuf, out: &mut [i32]) -> Res<()> {
                for (i, r) in s.r.iter().enumerate() {
                    out[i] = r.sess * 10000 + r.pos + 1;
                }
                Ok(())
            }
            fn has_round(&self) -> bool { false }
            fn round(&self, _: i32, _: i64, _: i32, _: i32, _: i32) -> Res<()> { Ok(()) }
            fn has_prompt(&self) -> bool { false }
            fn prompt(&self, _: i32, _: i32, _: i32) -> Res<()> { Ok(()) }
            fn has_emit(&self) -> bool { false }
            fn emit(&self, _: i32, _: &[i32], _: i32) -> Res<bool> { Ok(false) }
            fn has_lp(&self) -> bool { false }
            fn lp(&self, _: i32) -> Res<f32> { Ok(0.0) }
            fn has_dfl(&self) -> bool { false }
            fn dfl(&self, _: &DflReq) -> Res<DflDrafts> { Ok(DflDrafts::default()) }
            fn has_dfl_start(&self) -> bool { false }
            fn dfl_start(&self, _: i32) -> Res<i32> { Ok(0) }
            fn has_dsp(&self) -> bool { true }
            fn dsp(&self, r: &DflReq) -> Res<DspDrafts> {
                let mut o = DspDrafts::default();
                let base = r.pos0 + r.rows;
                for j in 1..DSP_B {
                    o.tok[j] = if (j as i32) <= self.acc_per_sess { r.sess * 10000 + base + j as i32 } else { 999999 };
                    o.lp[j] = if (j as i32) <= self.acc_per_sess { -0.05 } else { -3.0 };
                }
                Ok(o)
            }
            fn has_dsp_start(&self) -> bool { true }
            fn dsp_start(&self, _: i32) -> Res<i32> { Ok(0) }
            fn has_dsp_batch(&self) -> bool { true }
            fn dsp_batch(&self, r: &DspBatchReq) -> Res<DspBatchDrafts> {
                self.batch_calls.borrow_mut().push((r.count, r.bs, r.query));
                assert!(r.count * r.bs <= 32, "batch rows must fit M<=32: {}*{}", r.count, r.bs);
                let mut o = DspBatchDrafts::default();
                for i in 0..r.count as usize {
                    let base = r.pos0[i] + r.rows[i];
                    let q = r.sess[i];
                    for j in 1..r.bs as usize {
                        o.tok[i][j] = if (j as i32) <= self.acc_per_sess { q * 10000 + base + j as i32 } else { 999999 };
                        o.lp[i][j] = if (j as i32) <= self.acc_per_sess { -0.05 } else { -3.0 };
                    }
                }
                Ok(o)
            }
        }
        for &(c_n, exp_bs) in &[(2, 16), (3, 10), (4, 8), (6, 5), (8, 4)] {
            let eng = ConcEng { batch_calls: RefCell::new(Vec::new()), acc_per_sess: (exp_bs - 1).min(5) };
            let mut b = Batch::new(2, 32, 8, false, false, Cost::default(), eng);
            b.set_waterfill(true, 0.0).unwrap();
            let cfg = CDspCfg { on: true, kv: 15, adaptive: true, start_cand: CAND_DSP, direct_lp: 1.75, conc_max: 8, ..CDspCfg::default() };
            b.dspine(&cfg);
            let pr = [10, 11, 12, 13, 14, 15];
            let qs: Vec<i32> = (0..c_n).collect();
            for &q in &qs {
                let mut s = session(&pr, 30);
                s.dflash = true;
                b.admit(&[q], &[s]).unwrap();
            }
            for _ in 0..4 {
                if !b.round(&qs).unwrap() { break; }
            }
            let calls = b.e.batch_calls.borrow();
            assert!(!calls.is_empty(), "C={c_n} must invoke dsp_batch");
            assert!(calls.iter().any(|&(cnt, bs, q)| cnt == c_n && bs == exp_bs && q), "C={c_n} expected bs={exp_bs}, got {:?}", *calls);
            for &q in &qs {
                let st = b.dsp_stats(q);
                assert!(st.dsp_rounds >= 2, "C={c_n} slot {q} expected >=2 dsp_rounds, got {}", st.dsp_rounds);
                assert!(st.dsp_tokens > st.dsp_rounds * 2, "C={c_n} slot {q} expected >2 tok/round, got {}/{}", st.dsp_tokens, st.dsp_rounds);
            }
        }
    }

    #[test]
    fn dspine_r2v26_conc_transitions_1_to_3_to_1_exact() {
        struct TrEng;
        impl Engine for TrEng {
            fn run(&self, s: &StepBuf, out: &mut [i32]) -> Res<()> {
                for (i, r) in s.r.iter().enumerate() { out[i] = r.sess * 1000 + r.pos + 1; }
                Ok(())
            }
            fn has_round(&self) -> bool { false }
            fn round(&self, _: i32, _: i64, _: i32, _: i32, _: i32) -> Res<()> { Ok(()) }
            fn has_prompt(&self) -> bool { false }
            fn prompt(&self, _: i32, _: i32, _: i32) -> Res<()> { Ok(()) }
            fn has_emit(&self) -> bool { false }
            fn emit(&self, _: i32, _: &[i32], _: i32) -> Res<bool> { Ok(false) }
            fn has_lp(&self) -> bool { false }
            fn lp(&self, _: i32) -> Res<f32> { Ok(0.0) }
            fn has_dfl(&self) -> bool { false }
            fn dfl(&self, _: &DflReq) -> Res<DflDrafts> { Ok(DflDrafts::default()) }
            fn has_dfl_start(&self) -> bool { false }
            fn dfl_start(&self, _: i32) -> Res<i32> { Ok(0) }
            fn has_dsp(&self) -> bool { true }
            fn dsp(&self, r: &DflReq) -> Res<DspDrafts> {
                let mut o = DspDrafts::default();
                let base = r.pos0 + r.rows;
                for j in 1..DSP_B { o.tok[j] = r.sess * 1000 + base + j as i32; o.lp[j] = -0.05; }
                Ok(o)
            }
            fn has_dsp_start(&self) -> bool { true }
            fn dsp_start(&self, _: i32) -> Res<i32> { Ok(0) }
            fn has_dsp_batch(&self) -> bool { true }
            fn dsp_batch(&self, r: &DspBatchReq) -> Res<DspBatchDrafts> {
                let mut o = DspBatchDrafts::default();
                for i in 0..r.count as usize {
                    let base = r.pos0[i] + r.rows[i];
                    let q = r.sess[i];
                    for j in 1..r.bs as usize { o.tok[i][j] = q * 1000 + base + j as i32; o.lp[i][j] = -0.05; }
                }
                Ok(o)
            }
        }
        let mut b = Batch::new(2, 32, 8, false, false, Cost::default(), TrEng);
        b.set_waterfill(true, 0.0).unwrap();
        let cfg = CDspCfg { on: true, kv: 15, adaptive: true, start_cand: CAND_DSP, direct_lp: 1.75, conc_max: 8, ..CDspCfg::default() };
        b.dspine(&cfg);
        let pr = [1, 2, 3, 4];
        let mut s0 = session(&pr, 60); s0.dflash = true;
        b.admit(&[0], &[s0]).unwrap();
        // Solo round
        b.round(&[0]).unwrap();
        assert!(b.st[0].dfl);
        // Add 2 more short sessions -> C=3 (bs=10)
        let mut s1 = session(&pr, 8); s1.dflash = true;
        let mut s2 = session(&pr, 8); s2.dflash = true;
        b.admit(&[1], &[s1]).unwrap();
        b.admit(&[2], &[s2]).unwrap();
        b.round(&[0, 1, 2]).unwrap();
        assert!(b.st[0].dfl);
        // Finish s1 & s2, transition back to solo C=1 without touching stale positions >= bs
        for _ in 0..10 {
            if !b.round(&[0, 1, 2]).unwrap() { break; }
        }
        assert!(b.finished(0) && b.finished(1) && b.finished(2));
        // Verify exact lossless output of slot 0
        for (idx, &t) in b.st[0].tokens[pr.len()..].iter().enumerate() {
            assert_eq!(t, (pr.len() + idx) as i32, "slot 0 token mismatch at {idx}");
        }
    }

    #[test]
    fn dspine_r2v26_fc_dec_prior_override() {
        struct DummyEng;
        impl Engine for DummyEng {
            fn run(&self, _: &StepBuf, out: &mut [i32]) -> Res<()> { out.fill(0); Ok(()) }
            fn has_round(&self) -> bool { false }
            fn round(&self, _: i32, _: i64, _: i32, _: i32, _: i32) -> Res<()> { Ok(()) }
            fn has_prompt(&self) -> bool { false }
            fn prompt(&self, _: i32, _: i32, _: i32) -> Res<()> { Ok(()) }
            fn has_emit(&self) -> bool { false }
            fn emit(&self, _: i32, _: &[i32], _: i32) -> Res<bool> { Ok(false) }
            fn has_lp(&self) -> bool { false }
            fn lp(&self, _: i32) -> Res<f32> { Ok(0.0) }
            fn has_dfl(&self) -> bool { false }
            fn dfl(&self, _: &DflReq) -> Res<DflDrafts> { Ok(DflDrafts::default()) }
            fn has_dfl_start(&self) -> bool { false }
            fn dfl_start(&self, _: i32) -> Res<i32> { Ok(0) }
            fn has_dsp(&self) -> bool { true }
            fn dsp(&self, _: &DflReq) -> Res<DspDrafts> { Ok(DspDrafts::default()) }
            fn has_dsp_start(&self) -> bool { true }
            fn dsp_start(&self, _: i32) -> Res<i32> { Ok(0) }
        }
        let mut b = Batch::new(1, 32, 4, true, false, Cost::default(), DummyEng);
        let cfg = CDspCfg { on: true, kv: 15, adaptive: true, direct_lp: 1.55, fast_cal: 1.0, fc_dec: 0.50, fc_prior: 0.50, ..CDspCfg::default() };
        b.dspine(&cfg);
        assert!((b.dsp_fc_dec - 0.50).abs() < 1e-9);
        assert!((b.dsp_fc_prior - 0.50).abs() < 1e-9);
        let mut b_det = Batch::new(1, 32, 4, true, false, Cost::default(), DummyEng);
        let cfg_det = CDspCfg { det_debug: true, ..cfg };
        b_det.dspine(&cfg_det);
        assert_eq!(b_det.dsp_fc_dec, 0.0);
        assert_eq!(b_det.dsp_fc_prior, 0.0);
    }

    #[test]
    fn dspine_r2v27_conc_no_mtp_draft_hole_on_any_transition() {
        // Mirrors PrefixReuse::written(draft_end, first, count): asserts first <= draft_end on EVERY DRAFT step
        // across solo(lazy_mtp=1) -> conc C=2 (20 rounds, low acc) -> conc C=4 -> demote (C=5 > conc_max=4) -> solo C=1.
        struct ReuseAuditEng {
            draft_end: std::cell::RefCell<[i32; 8]>,
            dsp_ok: std::cell::Cell<i32>,
        }
        impl Engine for ReuseAuditEng {
            fn run(&self, s: &StepBuf, out: &mut [i32]) -> Res<()> {
                let mut de = self.draft_end.borrow_mut();
                for i in 0..s.sess.len() {
                    let q = s.sess[i] as usize;
                    let r0 = s.row0[i] as usize;
                    let n = s.rows[i];
                    let first = s.r[r0].pos;
                    if s.kind == DRAFT {
                        assert!(
                            first >= 0 && first <= de[q] && n > 0,
                            "PrefixReuse::written hole on slot {q}: first={first} > draft_end={} (n={n})",
                            de[q]
                        );
                        de[q] = de[q].max(first + n);
                    }
                    for j in 0..n as usize {
                        out[r0 + j] = s.r[r0 + j].pos + 1;
                    }
                }
                Ok(())
            }
            fn has_round(&self) -> bool { false }
            fn round(&self, _: i32, _: i64, _: i32, _: i32, _: i32) -> Res<()> { Ok(()) }
            fn has_prompt(&self) -> bool { false }
            fn prompt(&self, _: i32, _: i32, _: i32) -> Res<()> { Ok(()) }
            fn has_emit(&self) -> bool { false }
            fn emit(&self, _: i32, _: &[i32], _: i32) -> Res<bool> { Ok(false) }
            fn has_lp(&self) -> bool { true }
            fn lp(&self, _: i32) -> Res<f32> { Ok(-0.05) }
            fn has_dfl(&self) -> bool { false }
            fn dfl(&self, _: &DflReq) -> Res<DflDrafts> { Ok(DflDrafts::default()) }
            fn has_dfl_start(&self) -> bool { false }
            fn dfl_start(&self, _: i32) -> Res<i32> { Ok(0) }
            fn has_dsp(&self) -> bool { true }
            fn dsp(&self, r: &DflReq) -> Res<DspDrafts> {
                let mut o = DspDrafts::default();
                let base = r.pos0 + r.rows;
                let ok = self.dsp_ok.get();
                for j in 1..DSP_B {
                    o.tok[j] = if j as i32 <= ok { base + j as i32 } else { -777 };
                    o.lp[j] = -0.05;
                }
                Ok(o)
            }
            fn has_dsp_start(&self) -> bool { true }
            fn dsp_start(&self, _: i32) -> Res<i32> { Ok(0) }
            fn has_dsp_batch(&self) -> bool { true }
            fn dsp_batch(&self, r: &DspBatchReq) -> Res<DspBatchDrafts> {
                let mut o = DspBatchDrafts::default();
                let ok = self.dsp_ok.get();
                for i in 0..r.count as usize {
                    let base = r.pos0[i] + r.rows[i];
                    for j in 1..(r.bs as usize).min(DSP_B) {
                        o.tok[i][j] = if j as i32 <= ok { base + j as i32 } else { -777 };
                        o.lp[i][j] = -0.05;
                    }
                }
                Ok(o)
            }
        }
        let eng = ReuseAuditEng { draft_end: std::cell::RefCell::new([0; 8]), dsp_ok: std::cell::Cell::new(1) };
        let mut b = Batch::new(2, 32, 8, true, false, Cost::default(), eng);
        b.waterfill = true;
        let cfg = CDspCfg {
            on: true, kv: 15, adaptive: true, draft_round: 5.3, start_cand: CAND_DSP,
            lazy_dfl: true, lazy_mtp: true, direct_lp: 1.75, conc_max: 4, ..CDspCfg::default()
        };
        b.dspine(&cfg);
        let pr: Vec<i32> = (0..16).collect();
        // Simulate retained prefix reuse hit: draft_end initialized to pr.len() - 1
        b.e.draft_end.borrow_mut()[0] = pr.len() as i32 - 1;
        let mut s0 = session(&pr, 120); s0.first = pr.len() as i32 - 1; s0.dflash = true;
        b.admit(&[0], &[s0]).unwrap();
        // 2 solo rounds with lazy_mtp=1 (creates solo mtp_defer_from)
        b.round(&[0]).unwrap();
        b.round(&[0]).unwrap();
        assert!(b.dsp_slots[0].mtp_defer_from >= 0);
        // Admit slot 1 -> enter conc_dsp C=2 for 20 low-acc rounds (previously crashed at round 12 via dsp_conc_mtp!)
        b.e.draft_end.borrow_mut()[1] = pr.len() as i32 - 1;
        let mut s1 = session(&pr, 40); s1.first = pr.len() as i32 - 1; s1.dflash = true;
        b.admit(&[1], &[s1]).unwrap();
        for _ in 0..20 {
            b.round(&[0, 1]).unwrap();
        }
        assert!(b.dsp_slots[0].mtp_hole && b.dsp_slots[1].mtp_hole);
        // Admit slots 2, 3, 4 -> C=5 > conc_max=4 triggers demote()! Must NOT crash with PrefixReuse hole!
        for q in 2..=4i32 {
            b.e.draft_end.borrow_mut()[q as usize] = pr.len() as i32 - 1;
            let mut sq = session(&pr, 8); sq.first = pr.len() as i32 - 1; sq.dflash = true;
            b.admit(&[q], &[sq]).unwrap();
        }
        for _ in 0..15 {
            if !b.round(&[0, 1, 2, 3, 4]).unwrap() { break; }
        }
        // Finish slot 0 back in solo or demoted mode and verify lossless exact tokens
        for _ in 0..200 {
            if !b.round(&[0, 1, 2, 3, 4]).unwrap() { break; }
        }
        assert!(b.finished(0));
        for (idx, &t) in b.st[0].tokens[pr.len()..].iter().enumerate() {
            assert_eq!(t, (pr.len() + idx) as i32, "slot 0 mismatch at {idx}");
        }
    }

    #[test]
    fn dspine_r2v28_conc_mb48_and_calibrated_wide_verify() {
        let mut sl = DspSpecLen::default();
        sl.table = [0.0, 30.4, 38.8, 45.8, 52.1, 57.7, 62.9, 67.7, 72.2, 76.5, 80.6, 84.5, 88.2, 91.8, 95.2, 98.6, 101.8];
        sl.table_long = sl.table;
        // Default conc_v16=0, conc_slope=0.65 preserves exact r2v27 wide slope
        assert!((sl.verify_ms_ctx_wide(16, 0) - 101.8).abs() < 1e-6);
        let exp_32 = 101.8 + ((101.8 - 72.2) / 8.0 * 0.65) * 16.0;
        assert!((sl.verify_ms_ctx_wide(32, 0) - exp_32).abs() < 1e-6);
        // Calibrated conc_v16=86.0, conc_slope=0.40 leaves solo verify_ms_ctx untouched while flattening concurrent M=9..48
        sl.conc_v16 = 86.0;
        sl.conc_slope = 0.40;
        assert!((sl.verify_ms_ctx(16, 0) - 101.8).abs() < 1e-6); // solo untouched!
        assert!((sl.verify_ms_ctx_wide(16, 0) - 86.0).abs() < 1e-6);
        assert!(sl.verify_ms_ctx_wide(48, 0) < sl.verify_ms_ctx_wide(16, 0) + 28.0);

        // Verify bs = (48 / S).min(16) across S=2..8 fits MB=48, KB_MAX=45, N_PREDS_B=675
        struct RecEng(std::cell::RefCell<Vec<(i32, i32)>>);
        impl Engine for RecEng {
            fn run(&self, s: &StepBuf, out: &mut [i32]) -> Res<()> {
                for i in 0..s.r.len() { out[i] = 100 + s.r[i].pos + 1; }
                Ok(())
            }
            fn has_round(&self) -> bool { false }
            fn round(&self, _: i32, _: i64, _: i32, _: i32, _: i32) -> Res<()> { Ok(()) }
            fn has_prompt(&self) -> bool { false }
            fn prompt(&self, _: i32, _: i32, _: i32) -> Res<()> { Ok(()) }
            fn has_emit(&self) -> bool { false }
            fn emit(&self, _: i32, _: &[i32], _: i32) -> Res<bool> { Ok(false) }
            fn has_lp(&self) -> bool { true }
            fn lp(&self, _: i32) -> Res<f32> { Ok(-0.05) }
            fn has_dfl(&self) -> bool { false }
            fn dfl(&self, _: &DflReq) -> Res<DflDrafts> { Ok(DflDrafts::default()) }
            fn has_dfl_start(&self) -> bool { false }
            fn dfl_start(&self, _: i32) -> Res<i32> { Ok(0) }
            fn has_dsp(&self) -> bool { true }
            fn dsp(&self, r: &DflReq) -> Res<DspDrafts> {
                let mut o = DspDrafts::default();
                for j in 1..DSP_B { o.tok[j] = 100 + r.pos0 + r.rows + j as i32; o.lp[j] = -0.05; }
                Ok(o)
            }
            fn has_dsp_start(&self) -> bool { true }
            fn dsp_start(&self, _: i32) -> Res<i32> { Ok(0) }
            fn has_dsp_batch(&self) -> bool { true }
            fn dsp_batch(&self, r: &DspBatchReq) -> Res<DspBatchDrafts> {
                self.0.borrow_mut().push((r.count, r.bs));
                let mut o = DspBatchDrafts::default();
                for si in 0..r.count as usize {
                    for j in 1..r.bs as usize {
                        o.tok[si][j] = 100 + r.pos0[si] + r.rows[si] + j as i32;
                        o.lp[si][j] = -0.05;
                    }
                }
                Ok(o)
            }
        }
        for s_n in [2, 3, 4, 6, 8] {
            let eng = RecEng(std::cell::RefCell::new(Vec::new()));
            let mut b = Batch::new(2, 48, 8, false, false, Cost::default(), eng);
            b.waterfill = true;
            let cfg = CDspCfg {
                on: true, kv: 15, adaptive: true, draft_round: 5.3, start_cand: CAND_DSP,
                direct_lp: 1.75, conc_max: 8, conc_mb: 48, conc_slope: 0.45, conc_v16: 86.0, conc_dms: 7.5, conc_m48_min_s: 0,
                ..CDspCfg::default()
            };
            b.dspine(&cfg);
            let pr = [1, 2, 3, 4];
            let qs: Vec<i32> = (0..s_n).collect();
            for &q in &qs {
                let mut s = session(&pr, 40); s.dflash = true;
                b.admit(&[q], &[s]).unwrap();
            }
            for _ in 0..4 { b.round(&qs).unwrap(); }
            let calls = b.e.0.borrow();
            assert!(!calls.is_empty());
            let exp_bs = (48 / s_n).min(16);
            for &(cnt, bs) in calls.iter() {
                assert_eq!(cnt, s_n);
                assert_eq!(bs, exp_bs);
                assert!(cnt * bs <= 48);
                assert!(cnt * (bs - 1) <= 45);
                assert!(cnt * (1 + (bs - 2) * 16) <= 675);
            }
        }

        // Verify r2v29 dual-tier conc_m48_min_s=5 keeps S=2..4 in fast B32 (S*bs <= 32, nd<=30, np<=450) and unlocks B48 for S=5..8
        for s_n in [2, 3, 4, 5, 6, 8] {
            let eng = RecEng(std::cell::RefCell::new(Vec::new()));
            let mut b = Batch::new(2, 48, 8, false, false, Cost::default(), eng);
            b.waterfill = true;
            let cfg = CDspCfg {
                on: true, kv: 15, adaptive: true, draft_round: 5.3, start_cand: CAND_DSP,
                direct_lp: 1.75, conc_max: 8, conc_mb: 48, conc_m48_min_s: 5,
                ..CDspCfg::default()
            };
            b.dspine(&cfg);
            let pr = [1, 2, 3, 4];
            let qs: Vec<i32> = (0..s_n).collect();
            for &q in &qs {
                let mut s = session(&pr, 40); s.dflash = true;
                b.admit(&[q], &[s]).unwrap();
            }
            for _ in 0..4 { b.round(&qs).unwrap(); }
            let calls = b.e.0.borrow();
            assert!(!calls.is_empty(), "expected dsp_batch calls for S={s_n}");
            let eff_mb = if s_n < 5 { 32 } else { 48 };
            let exp_bs = (eff_mb / s_n).min(16);
            let exp_kb = (eff_mb / 16) * 15;
            let exp_npb = (eff_mb / 16) * 225;
            for &(cnt, bs) in calls.iter() {
                assert_eq!(cnt, s_n);
                assert_eq!(bs, exp_bs);
                assert!(cnt * bs <= eff_mb);
                assert!(cnt * (bs - 1) <= exp_kb);
                assert!(cnt * (1 + (bs - 2) * 16) <= exp_npb);
            }
        }
    }

    #[test]
    fn dspine_r2v27_lazy_mtp_handoff_no_round1_phantom_hijack() {
        // Verify that with lazy_mtp=1 + mtp_handoff=1.80, round 1 d1_ok=1 does NOT pollute sel.m.rounds=1
        // and falsely hijack a healthy >= 2.5 tok/rd DSpine session into MTP during a brief dip.
        struct DipEng { round_no: std::cell::Cell<i32> }
        impl Engine for DipEng {
            fn run(&self, s: &StepBuf, out: &mut [i32]) -> Res<()> {
                for (o, r) in out.iter_mut().zip(&s.r) { *o = r.pos + 1; }
                Ok(())
            }
            fn has_round(&self) -> bool { false }
            fn round(&self, _: i32, _: i64, _: i32, _: i32, _: i32) -> Res<()> { Ok(()) }
            fn has_prompt(&self) -> bool { false }
            fn prompt(&self, _: i32, _: i32, _: i32) -> Res<()> { Ok(()) }
            fn has_emit(&self) -> bool { false }
            fn emit(&self, _: i32, _: &[i32], _: i32) -> Res<bool> { Ok(false) }
            fn has_lp(&self) -> bool { true }
            fn lp(&self, _: i32) -> Res<f32> { Ok(-0.02) }
            fn has_dfl(&self) -> bool { false }
            fn dfl(&self, _: &DflReq) -> Res<DflDrafts> { Ok(DflDrafts::default()) }
            fn has_dfl_start(&self) -> bool { false }
            fn dfl_start(&self, _: i32) -> Res<i32> { Ok(0) }
            fn has_dsp(&self) -> bool { true }
            fn dsp(&self, r: &DflReq) -> Res<DspDrafts> {
                let mut o = DspDrafts::default();
                let rn = self.round_no.get();
                self.round_no.set(rn + 1);
                // Healthy 4 tok/rd, except a brief 8-round dip (rounds 10..17) with 0 accepted drafts
                let ok = if (10..18).contains(&rn) { 0 } else { 3 };
                let base = r.pos0 + r.rows;
                for j in 1..DSP_B {
                    o.tok[j] = if j <= ok { base + j as i32 } else { -999 };
                    o.lp[j] = -0.05;
                }
                Ok(o)
            }
            fn has_dsp_start(&self) -> bool { true }
            fn dsp_start(&self, _: i32) -> Res<i32> { Ok(0) }
        }
        let mut b = Batch::new(1, 32, 2, true, false, Cost::default(), DipEng { round_no: std::cell::Cell::new(0) });
        let mut ds = DSel::default();
        ds.on = true; ds.dwell = 8; ds.margin = 0.10; ds.probe = 24; ds.model = 1;
        ds.tab = DSelTable { v: [0.0, 30.4, 38.8, 45.8, 52.1, 57.7, 62.9, 67.7, 72.2], d: 6.3, m: 3.5, e: 1.3, p: 5.5, r: 0.92, ..DSelTable::default() };
        b.dsel(ds);
        let cfg = CDspCfg {
            on: true, kv: 15, adaptive: true, draft_round: 5.3, age_r: 0.92,
            start_cand: CAND_DSP, lazy_dfl: true, lazy_mtp: true, mtp_handoff: 1.80, dsel_ctx: true,
            ..CDspCfg::default()
        };
        b.dspine(&cfg);
        let pr: Vec<i32> = (0..20).collect();
        let mut ss = session(&pr, 200); ss.dflash = true;
        b.admit(&[0], &[ss]).unwrap();
        for _ in 0..35 {
            if !b.round(&[0]).unwrap() { break; }
        }
        assert_eq!(b.sel.m.rounds, 0, "lazy_mtp round-1 must not pollute sel.m.rounds");
        assert_eq!(b.dsp_stats(0).cand, CAND_DSP, "healthy DSpine must not be falsely hijacked by round-1 phantom MTP rate");
        assert_eq!(b.stats[0].switches, 0, "expected 0 switches on healthy DSpine prompt");
    }

    #[test]
    fn conc_dsp_pld_all_and_partial() {
        use std::cell::RefCell;
        struct ConcPldEng {
            calls: RefCell<Vec<DspBatchReq>>,
            truth: Vec<Vec<i32>>,
        }
        impl Engine for ConcPldEng {
            fn run(&self, s: &StepBuf, out: &mut [i32]) -> Res<()> {
                for (i, r) in s.r.iter().enumerate() {
                    out[i] = self.truth[r.sess as usize].get((r.pos + 1) as usize).copied().unwrap_or(999);
                }
                Ok(())
            }
            fn has_round(&self) -> bool { false }
            fn round(&self, _: i32, _: i64, _: i32, _: i32, _: i32) -> Res<()> { Ok(()) }
            fn has_prompt(&self) -> bool { false }
            fn prompt(&self, _: i32, _: i32, _: i32) -> Res<()> { Ok(()) }
            fn has_emit(&self) -> bool { false }
            fn emit(&self, _: i32, _: &[i32], _: i32) -> Res<bool> { Ok(false) }
            fn has_lp(&self) -> bool { false }
            fn lp(&self, _: i32) -> Res<f32> { Ok(0.0) }
            fn has_dfl(&self) -> bool { false }
            fn dfl(&self, _: &DflReq) -> Res<DflDrafts> { Ok(DflDrafts::default()) }
            fn has_dfl_start(&self) -> bool { false }
            fn dfl_start(&self, _: i32) -> Res<i32> { Ok(0) }
            fn has_dsp(&self) -> bool { true }
            fn dsp(&self, _r: &DflReq) -> Res<DspDrafts> {
                Ok(DspDrafts { tok: [77; DSP_B], lp: [-0.4; DSP_B] })
            }
            fn has_dsp_start(&self) -> bool { true }
            fn dsp_start(&self, _: i32) -> Res<i32> { Ok(0) }
            fn has_dsp_batch(&self) -> bool { true }
            fn dsp_batch(&self, r: &DspBatchReq) -> Res<DspBatchDrafts> {
                self.calls.borrow_mut().push(*r);
                let mut out = DspBatchDrafts::default();
                for j in 0..(r.count as usize) {
                    out.tok[j] = [77; DSP_B];
                    out.lp[j] = [-0.4; DSP_B];
                }
                Ok(out)
            }
        }
        let mut p_rep: Vec<i32> = (1000..1128).collect();
        p_rep.extend(1000..1040);
        let mut truth_rep = p_rep.clone();
        truth_rep.extend(1040..1128);
        let p_norep: Vec<i32> = (2000..2168).collect();
        let mut truth_norep = p_norep.clone();
        truth_norep.extend(3000..3088);

        // Case 1: ALL concurrent sessions hit Tier-1 PLD -> req.query must become false!
        {
            let e = ConcPldEng { calls: RefCell::new(Vec::new()), truth: vec![truth_rep.clone(), truth_rep.clone()] };
            let mut b = Batch::new(4, 48, 3, true, false, Cost::default(), e);
            let mut cfg = CDspCfg { on: true, kv: 15, adaptive: true, start_cand: CAND_DSP, direct_lp: 1.75, conc_max: 8, conc_mb: 32, pld: 16, pld_min_ctx: 64, ..CDspCfg::default() };
            cfg.conc_slope = 0.45;
            b.dspine(&cfg);
            let mut s0 = session(&p_rep, 40); s0.dflash = true;
            let mut s1 = session(&p_rep, 40); s1.dflash = true;
            b.admit(&[0, 1], &[s0, s1]).unwrap();
            for _ in 0..8 {
                if !b.round(&[0, 1]).unwrap() { break; }
            }
            let calls = b.e.calls.borrow();
            assert!(!calls.is_empty(), "expected dsp_batch calls");
            assert!(calls.iter().any(|c| !c.query), "all-PLD concurrent batch must skip DSpine query (query=false)");
            assert!(b.dsp_stats(0).pld_rounds > 0 && b.dsp_stats(1).pld_rounds > 0, "both sessions must record concurrent PLD hits");
        }
        // Case 2: Partial PLD (sess 0 hits PLD, sess 1 does not) -> query=true, sess 0 still uses PLD!
        {
            let e = ConcPldEng { calls: RefCell::new(Vec::new()), truth: vec![truth_rep.clone(), truth_norep.clone()] };
            let mut b = Batch::new(4, 48, 3, true, false, Cost::default(), e);
            let mut cfg = CDspCfg { on: true, kv: 15, adaptive: true, start_cand: CAND_DSP, direct_lp: 1.75, conc_max: 8, conc_mb: 32, pld: 16, pld_min_ctx: 64, ..CDspCfg::default() };
            cfg.conc_slope = 0.45;
            b.dspine(&cfg);
            let mut s0 = session(&p_rep, 40); s0.dflash = true;
            let mut s1 = session(&p_norep, 40); s1.dflash = true;
            b.admit(&[0, 1], &[s0, s1]).unwrap();
            for _ in 0..4 {
                if !b.round(&[0, 1]).unwrap() { break; }
            }
            let calls = b.e.calls.borrow();
            assert!(calls.iter().any(|c| c.query), "partial-PLD batch must still run DSpine query for non-PLD session");
            assert!(b.dsp_stats(0).pld_rounds > 0, "session 0 must get concurrent PLD hits");
            assert_eq!(b.dsp_stats(1).pld_rounds, 0, "session 1 must not false-hit PLD");
        }
    }
}
