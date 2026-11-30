//! gr8 pack loader. Builds a rank's device image (the pack's bytes at the manifest's offsets) from the pack file and,
//! for a sparse pack (--v2-refs), the ranges its rank<r>.sources
//! names. Worker threads fill fixed-size chunks of the image in parallel, each into its own pinned staging buffer, and
//! hand every chunk to the caller's copy callback (cudaMemcpy in g6m4). The image is byte for byte the one
//! engine/loader/devimage.cpp builds. Nothing is hashed: checking the files is an offline step.
//!
//! Environment:
//!   GR8_LOAD_MODE=read   (default) pread into the staging buffers, O_DIRECT where aligned; nothing is mapped
//!   GR8_LOAD_MODE=mmap   map every file at start; workers prefault a range, copy it out and drop its pages
//!                       (the base for serving from resident pages; slower: 2.2-2.5 GB/s against 3.3 at TP4)
//!   GR8_LOAD_THREADS=8   worker threads (8 and 16 read equally fast at TP4: the NVMe is the limit)
//!   GR8_LOAD_CHUNK_MB=32 bytes of image per chunk (each worker holds one staging buffer of this size)
//!   GR8_LOAD_MERGE_KB=0  0 = one read per range. N > 0 (read mode): each chunk's file ranges sorted by file offset,
//!                       ranges of one file at most N KB apart read with one pread into a scratch buffer and copied
//!                       out (fill_merged). Same bytes; the gaps are read too.
//!   GR8_LOAD_COMPACT=DIR reads the ranges of a source file from its compacted copy under DIR where DIR holds a map
//!                       for it (Plan::remap_compact). Same bytes.
//!
//! g6l_v2_plan plans an image without a v2 pack: the base pack's tensors, with the v2 experts read from the raw width
//! files at the offsets of the index slices (src/v2plan.rs). g6l_release_plan plans one from the exlr8 release alone,
//! no pack at all (src/release.rs): the image's other tensors are copied from the dense files or computed from them
//! at load (Op::Gen). g6l_plan_load then loads either like a pack.

pub mod codebook;
pub mod compact;
pub mod dflash2;
pub mod dr3;
pub mod dspine;
pub mod ds41;
pub mod embed_plan;
pub mod ernie55;
pub mod exlr8;
pub mod fetch;
pub mod gencache;
pub mod ink2;
pub mod json;
pub mod layout;
pub mod nvfp4;
mod plan;
pub mod hy4;
pub mod qw38;
pub mod records;
pub mod release;
pub mod sha256;
mod sys;
pub mod tts_plan;
pub mod v2plan;
pub mod xxh64;

use plan::{Op, Plan};
use std::ffi::{c_char, c_void, CStr};
use std::fs::File;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

const ALIGN: u64 = 4096;

#[repr(C)]
pub struct G6lExtent {
    pub offset: u64,
    pub nbytes: u64,
}

/// What the loader writes into. Staging buffers come from `alloc_staging` (pinned host memory in g6m4); `copy` moves
/// `n` bytes at `src` to image offset `dst_off` and returns 0 on success. Each worker calls `copy` with its own index.
#[repr(C)]
pub struct G6lSink {
    pub ctx: *mut c_void,
    pub alloc_staging: extern "C" fn(ctx: *mut c_void, n: usize) -> *mut c_void,
    pub free_staging: extern "C" fn(ctx: *mut c_void, p: *mut c_void),
    pub copy: extern "C" fn(ctx: *mut c_void, worker: i32, dst_off: u64, src: *const c_void, n: usize) -> i32,
}

#[repr(C)]
#[derive(Default)]
pub struct G6lStats {
    pub seconds: f64,
    pub image_bytes: u64,
    pub read_bytes: u64,
    pub ranges: u64,
    pub threads: u32,
    pub mode: u32, // 0 mmap, 1 read
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Mmap,
    Read,
}

struct Src {
    buffered: File,
    direct: Option<File>,
    map: Option<sys::Map>,
}

struct Loader<'a> {
    plan: Plan,
    files: Vec<Src>,
    mode: Mode,
    sink: &'a G6lSink,
    cache: Option<&'a gencache::GenCache>,
    /// GR8_LOAD_MERGE_KB in bytes; None = one read per range
    merge: Option<u64>,
}

/// One worker's buffers: Item128 halves (`half`, `perm`) and the merged reads (`scratch`, empty when merging is off).
struct Bufs {
    half: sys::AlignedBuf,
    perm: sys::AlignedBuf,
    scratch: Option<sys::AlignedBuf>,
    scratch_len: usize,
}

unsafe impl Sync for Loader<'_> {}

// Per-op profiling of the load, GR8_LOAD_PROF=1 (cu-fastboot arm A, ported to DS41): ns/bytes/count triplets printed at
// the end of run(). Off = one relaxed atomic load per op, no accumulation.
// bases: 0 zero | 3 pack | 6 copy | 9 O_DIRECT head | 12 buffered tail | 15 mem | 18 gen
//        21 i128_read | 24 i128_geom | 27 segs iterated | 28 segs <= 64KB | 29 merged preads (bytes read)
fn prof_on() -> bool {
    gr8knobs::LOAD_PROF.get()
}
#[allow(clippy::declare_interior_mutable_const)]
const PROF0: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PROF: [std::sync::atomic::AtomicU64; 32] = [PROF0; 32];
#[inline]
fn prof_op<F: FnOnce() -> R, R>(base: usize, bytes: u64, f: F) -> R {
    use std::sync::atomic::Ordering::Relaxed;
    if !prof_on() {
        return f();
    }
    let t = std::time::Instant::now();
    let r = f();
    PROF[base].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
    PROF[base + 1].fetch_add(bytes, Relaxed);
    PROF[base + 2].fetch_add(1, Relaxed);
    r
}

impl Loader<'_> {
    /// Copies file bytes `off..off + dst.len()` of file `f` into `dst`.
    fn read(&self, f: usize, off: u64, dst: &mut [u8]) -> Result<(), String> {
        let s = &self.files[f];
        let name = &self.plan.files[f];
        if let Some(m) = &s.map {
            return m.copy_out(off, dst).map_err(|e| format!("{name}: {e}"));
        }
        let mut done = 0usize;
        // O_DIRECT for the 4096-aligned head of the range when the destination is aligned too
        if let Some(d) = &s.direct {
            if off.is_multiple_of(ALIGN) && (dst.as_ptr() as u64).is_multiple_of(ALIGN) {
                let head = dst.len() / ALIGN as usize * ALIGN as usize;
                if head > 0 {
                    prof_op(9, head as u64, ||
                        read_exact_at(d, &mut dst[..head], off).map_err(|e| format!("{name}: {e} (O_DIRECT)")))?;
                    done = head;
                }
            }
        }
        if done < dst.len() {
            prof_op(12, (dst.len() - done) as u64, ||
                read_exact_at(&s.buffered, &mut dst[done..], off + done as u64).map_err(|e| format!("{name}: {e}")))?;
            sys::fadvise_dontneed(&s.buffered, off + done as u64, (dst.len() - done) as u64);
        }
        Ok(())
    }

    /// Fills image bytes `a..a + buf.len()`: pack-file data first, then the source ranges over it.
    fn fill(&self, a: u64, buf: &mut [u8], bufs: &mut Bufs) -> Result<u64, String> {
        let b = a + buf.len() as u64;
        prof_op(0, buf.len() as u64, || buf.fill(0));
        let mut read = 0u64;
        for &(x, y) in self.plan.pack_data(a, b) {
            let (x, y) = (x.max(a), y.min(b));
            prof_op(3, y - x, || self.read(0, x, &mut buf[(x - a) as usize..(y - a) as usize]))?;
            read += y - x;
        }
        let merged = self.merge.is_some() && bufs.scratch.is_some();
        if merged {
            read += self.fill_merged(a, buf, bufs)?;
        }
        let Bufs { half, perm, .. } = bufs;
        for s in self.plan.sources(a, b) {
            if merged && matches!(s.op, Op::Copy | Op::Item128 { .. }) {
                continue;
            }
            if prof_on() {
                use std::sync::atomic::Ordering::Relaxed;
                PROF[27].fetch_add(1, Relaxed);
                if s.nbytes <= 65536 {
                    PROF[28].fetch_add(1, Relaxed);
                }
            }
            let (x, y) = (s.pack_off.max(a), (s.pack_off + s.nbytes).min(b));
            match s.op {
                Op::Copy => {
                    let off = s.file_off + (x - s.pack_off);
                    prof_op(6, y - x, || self.read(s.file, off, &mut buf[(x - a) as usize..(y - a) as usize]))?;
                    read += y - x;
                }
                Op::Mem => {
                    let m = &self.plan.mems[s.file];
                    prof_op(15, y - x, || {
                        buf[(x - a) as usize..(y - a) as usize]
                            .copy_from_slice(&m[(x - s.pack_off) as usize..(y - s.pack_off) as usize])
                    });
                }
                Op::Gen => {
                    let g = &self.plan.gens[s.file];
                    let m = prof_op(18, y - x, || g.get(self.cache, s.pack_off))?;
                    prof_op(18, 0, || {
                        buf[(x - a) as usize..(y - a) as usize]
                            .copy_from_slice(&m[(x - s.pack_off) as usize..(y - s.pack_off) as usize])
                    });
                    g.used(y - x);
                }
                Op::Item128 { hidden } => {
                    let n = s.nbytes as usize;
                    prof_op(21, n as u64, || self.read(s.file, s.file_off, half.slice(n)))?;
                    prof_op(24, n as u64, || plan::item128_to_g6_geometry(half.slice(n), perm.slice(n), hidden));
                    buf[(x - a) as usize..(y - a) as usize]
                        .copy_from_slice(&perm.slice(n)[(x - s.pack_off) as usize..(y - s.pack_off) as usize]);
                    read += s.nbytes;
                }
            }
        }
        Ok(read)
    }

    /// The Copy and Item128 ranges of image bytes `a..a + buf.len()`, read in file order: ranges of one file whose gap
    /// is at most `self.merge` bytes share one pread into `bufs.scratch` (up to its size), then each is copied to its
    /// place in `buf` (an Item128 range through its permutation). Returns the bytes read, gaps included.
    fn fill_merged(&self, a: u64, buf: &mut [u8], bufs: &mut Bufs) -> Result<u64, String> {
        let b = a + buf.len() as u64;
        let gap = self.merge.unwrap_or(0);
        let cap = bufs.scratch_len as u64;
        // (file, first file byte, end file byte, seg): an Item128 range is read whole, a Copy range only inside a..b
        let mut v: Vec<(usize, u64, u64, &plan::Seg)> = Vec::new();
        for s in self.plan.sources(a, b) {
            match s.op {
                Op::Copy => {
                    let (x, y) = (s.pack_off.max(a), (s.pack_off + s.nbytes).min(b));
                    let off = s.file_off + (x - s.pack_off);
                    v.push((s.file, off, off + (y - x), s));
                }
                Op::Item128 { .. } => v.push((s.file, s.file_off, s.file_off + s.nbytes, s)),
                _ => {}
            }
        }
        v.sort_unstable_by_key(|e| (e.0, e.1));
        let scratch = bufs.scratch.as_mut().unwrap();
        let mut read = 0u64;
        let mut i = 0;
        while i < v.len() {
            let (f, lo) = (v[i].0, v[i].1 / ALIGN * ALIGN);
            let mut hi = v[i].2;
            let mut j = i + 1;
            while j < v.len() && v[j].0 == f && v[j].1 <= hi.saturating_add(gap) && v[j].2.max(hi) - lo <= cap {
                hi = hi.max(v[j].2);
                j += 1;
            }
            if hi - lo > cap {
                return Err(format!("{}: range of {} bytes past the merge buffer of {cap}", self.plan.files[f], hi - lo));
            }
            let run = scratch.slice((hi - lo) as usize);
            prof_op(29, hi - lo, || self.read(f, lo, run))?;
            read += hi - lo;
            for &(_, x0, x1, s) in &v[i..j] {
                let src = &run[(x0 - lo) as usize..(x1 - lo) as usize];
                match s.op {
                    Op::Copy => {
                        let x = s.pack_off.max(a);
                        buf[(x - a) as usize..(x - a) as usize + src.len()].copy_from_slice(src);
                    }
                    Op::Item128 { hidden } => {
                        let n = s.nbytes as usize;
                        let perm = bufs.perm.slice(n);
                        prof_op(24, n as u64, || plan::item128_to_g6_geometry(src, perm, hidden));
                        let (x, y) = (s.pack_off.max(a), (s.pack_off + s.nbytes).min(b));
                        buf[(x - a) as usize..(y - a) as usize]
                            .copy_from_slice(&perm[(x - s.pack_off) as usize..(y - s.pack_off) as usize]);
                    }
                    _ => unreachable!(),
                }
            }
            i = j;
        }
        Ok(read)
    }
}

fn read_exact_at(f: &File, mut buf: &mut [u8], mut off: u64) -> std::io::Result<()> {
    while !buf.is_empty() {
        match f.read_at(buf, off) {
            Ok(0) => return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, format!("short read at {off}"))),
            Ok(n) => {
                buf = &mut buf[n..];
                off += n as u64;
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// GR8_KVB (#50): `fp8` plans kv_b (UK / UV) as the release's block FP8 bytes and scales, `bf16` as BF16.
fn kvb_rot() -> bool { gr8knobs::KV4_FOLD.get() }

fn kvb_fp8() -> Result<bool, String> {
    Ok(gr8knobs::KVB.get() == "fp8")
}

fn open_src(path: &str, mode: Mode) -> Result<Src, String> {
    let buffered = File::open(path).map_err(|e| format!("cannot open {path}: {e}"))?;
    let (direct, map) = match mode {
        Mode::Read => (std::fs::OpenOptions::new().read(true).custom_flags(sys::O_DIRECT).open(path).ok(), None),
        Mode::Mmap => (None, Some(sys::Map::new(&buffered).map_err(|e| format!("cannot map {path}: {e}"))?)),
    };
    Ok(Src { buffered, direct, map })
}

/// Loads the image. `tensors` are the manifest's (offset, nbytes); `sources` is None for a full pack.
pub fn load(pack: &str, pack_bytes: u64, tensors: &[G6lExtent], sources: Option<&str>, root: Option<&str>,
            sink: &G6lSink) -> Result<G6lStats, String> {
    let t0 = Instant::now();
    run(Plan::new(pack, pack_bytes, tensors, sources, root)?, pack_bytes, sink, t0, None)
}

/// Fills image bytes 0..pack_bytes from `plan` through `sink`. The stats count time from `t0`.
fn run(plan: Plan, pack_bytes: u64, sink: &G6lSink, t0: Instant, cache: Option<&gencache::GenCache>)
    -> Result<G6lStats, String> {
    let mode = if gr8knobs::LOAD_MODE.get() == "mmap" { Mode::Mmap } else { Mode::Read };
    let threads = gr8knobs::LOAD_THREADS.get() as usize;
    let chunk = (gr8knobs::LOAD_CHUNK_MB.get() as u64) << 20;
    let merge = match gr8knobs::LOAD_MERGE_KB.get() {
        0 => None,
        kb => Some(kb as u64 * 1024),
    };
    run_cfg(plan, pack_bytes, sink, t0, cache, mode, threads, chunk, merge, false)
}

#[allow(clippy::too_many_arguments)]
fn run_cfg(mut plan: Plan, pack_bytes: u64, sink: &G6lSink, t0: Instant, cache: Option<&gencache::GenCache>, mode: Mode,
           threads: usize, chunk: u64, merge: Option<u64>, skip_empty: bool) -> Result<G6lStats, String> {
    let merge = merge.filter(|_| mode == Mode::Read);
    if let Some(dir) = gr8knobs::LOAD_COMPACT.get() {
        sys::raise_nofile();
        let (nf, moved, left) = plan.remap_compact(dir)?;
        eprintln!("# load-compact: {dir}: {nf} compacted files, {moved} ranges read from them, {left} from the sources");
    }
    let files = plan.files.iter().map(|p| open_src(p, mode)).collect::<Result<Vec<_>, _>>()?;
    let l = Loader { plan, files, mode, sink, cache, merge };
    let nchunks = pack_bytes.div_ceil(chunk);
    let next = AtomicU64::new(0);
    let read_total = AtomicU64::new(0);
    let failed = AtomicBool::new(false);
    let error: Mutex<Option<String>> = Mutex::new(None);
    let max_half = l.plan.max_item128() as usize;
    let started = AtomicUsize::new(0);
    std::thread::scope(|sc| {
        for w in 0..threads {
            let (l, next, read_total, failed, error, started) = (&l, &next, &read_total, &failed, &error, &started);
            sc.spawn(move || {
                started.fetch_add(1, Ordering::Relaxed);
                let p = (l.sink.alloc_staging)(l.sink.ctx, chunk as usize) as *mut u8;
                if p.is_null() {
                    failed.store(true, Ordering::Relaxed);
                    error.lock().unwrap().get_or_insert(format!("worker {w}: no staging buffer of {chunk} bytes"));
                    return;
                }
                // a merged pread holds a chunk's ranges and the gaps between them: twice the chunk, plus one
                // Item128 range that starts before the chunk
                let scratch_len = (2 * chunk as usize + max_half).div_ceil(ALIGN as usize) * ALIGN as usize;
                let scratch = match l.merge.map(|_| sys::AlignedBuf::try_new(scratch_len)) {
                    Some(None) => {
                        failed.store(true, Ordering::Relaxed);
                        error.lock().unwrap().get_or_insert(format!(
                            "worker {w}: no merge scratch buffer of {scratch_len} bytes (GR8_LOAD_MERGE_KB; a smaller \
                             GR8_LOAD_CHUNK_MB or GR8_LOAD_THREADS needs less)"));
                        (l.sink.free_staging)(l.sink.ctx, p as *mut c_void);
                        return;
                    }
                    s => s.flatten(),
                };
                let mut bufs = Bufs {
                    half: sys::AlignedBuf::new(max_half.max(1)),
                    perm: sys::AlignedBuf::new(max_half.max(1)),
                    scratch,
                    scratch_len,
                };
                while !failed.load(Ordering::Relaxed) {
                    let c = next.fetch_add(1, Ordering::Relaxed);
                    if c >= nchunks {
                        break;
                    }
                    let a = c * chunk;
                    let n = chunk.min(pack_bytes - a) as usize;
                    if skip_empty && !l.plan.has_work(a, a + n as u64) {
                        continue;
                    }
                    let buf = unsafe { std::slice::from_raw_parts_mut(p, n) };
                    let r = l.fill(a, buf, &mut bufs).and_then(|read| {
                        read_total.fetch_add(read, Ordering::Relaxed);
                        match (l.sink.copy)(l.sink.ctx, w as i32, a, p as *const c_void, n) {
                            0 => Ok(()),
                            e => Err(format!("copy of image bytes {a}..{} failed ({e})", a + n as u64)),
                        }
                    });
                    if let Err(e) = r {
                        failed.store(true, Ordering::Relaxed);
                        error.lock().unwrap().get_or_insert(e);
                    }
                }
                (l.sink.free_staging)(l.sink.ctx, p as *mut c_void);
            });
        }
    });
    if prof_on() {
        use std::sync::atomic::Ordering::Relaxed;
        let g = |i: usize| PROF[i].load(Relaxed);
        let trip = |b: usize| format!("{:.2}s/{:.2}GB/{}", g(b) as f64 / 1e9, g(b + 1) as f64 / 1e9, g(b + 2));
        eprintln!("# load-prof zero={} pack={} copy={} direct={} buffered={} mem={} gen={} i128read={} i128geom={} segs={} small={} merged={}",
                  trip(0), trip(3), trip(6), trip(9), trip(12), trip(15), trip(18), trip(21), trip(24), g(27), g(28), trip(29));
    }
    if let Some(c) = cache {
        eprintln!("# gen-cache: {}", c.summary());
    }
    if let Some(e) = error.into_inner().unwrap() {
        return Err(e);
    }
    Ok(G6lStats {
        seconds: t0.elapsed().as_secs_f64(),
        image_bytes: pack_bytes,
        read_bytes: read_total.load(Ordering::Relaxed),
        ranges: l.plan.ranges() as u64,
        threads: threads as u32,
        mode: (l.mode == Mode::Read) as u32,
    })
}

fn cstr(p: *const c_char) -> Option<String> {
    (!p.is_null()).then(|| unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()).filter(|s| !s.is_empty())
}

/// C entry point (engine/loader-rs/g6load.h). Returns 0 on success; otherwise writes a message into `err`.
///
/// # Safety
/// `tensors` must point at `ntensors` extents, `sink` and `stats` must be valid, `err` must hold `errlen` bytes.
#[no_mangle]
pub unsafe extern "C" fn g6l_load(pack: *const c_char, pack_bytes: u64, tensors: *const G6lExtent, ntensors: usize,
                                  sources: *const c_char, root: *const c_char, sink: *const G6lSink,
                                  stats: *mut G6lStats, err: *mut c_char, errlen: usize) -> i32 {
    let ext = if ntensors == 0 { &[][..] } else { std::slice::from_raw_parts(tensors, ntensors) };
    let Some(pack) = cstr(pack) else { return write_err(err, errlen, "no pack path") };
    match load(&pack, pack_bytes, ext, cstr(sources).as_deref(), cstr(root).as_deref(), &*sink) {
        Ok(s) => {
            *stats = s;
            0
        }
        Err(e) => write_err(err, errlen, &e),
    }
}

/// Plans a rank's image from a base pack and the exlr8 v2 files (src/v2plan.rs) and writes its manifest to
/// `out_manifest`. Returns a handle for g6l_plan_load and g6l_plan_free, or NULL with a message in `err`.
///
/// # Safety
/// The strings must be NUL-terminated, `err` must hold `errlen` bytes.
#[no_mangle]
pub unsafe extern "C" fn g6l_v2_plan(base_manifest: *const c_char, base_pack: *const c_char, v2_dir: *const c_char,
                                     slices_dir: *const c_char, widths: *const c_char, out_manifest: *const c_char,
                                     err: *mut c_char, errlen: usize) -> *mut c_void {
    let t0 = Instant::now();
    let arg = |p, what| cstr(p).ok_or(format!("g6l_v2_plan: no {what}"));
    let r = (|| {
        let img = v2plan::plan(&arg(base_manifest, "base manifest")?, &arg(base_pack, "base pack")?,
                               &arg(v2_dir, "v2 dir")?, &arg(slices_dir, "slices dir")?, &arg(widths, "width manifest")?)?;
        let out = arg(out_manifest, "output manifest")?;
        std::fs::write(&out, img.manifest()).map_err(|e| format!("{out}: {e}"))?;
        // GR8_GEN_CACHE (gencache.rs): the key binds the engine binary, the planned manifest and the plan inputs
        let mut img = img;
        let (bm, bp, v2, sl, wd) = (arg(base_manifest, "base manifest")?, arg(base_pack, "base pack")?, arg(v2_dir, "v2 dir")?,
                                    arg(slices_dir, "slices dir")?, arg(widths, "width manifest")?);
        let key_text = format!("v2 base={bm} pack={bp} v2={v2} slices={sl} widths={wd}\n{}\n{}", img.manifest(),
                               gencache::source_identity(&[&bm, &bp, &v2, &sl, &wd]));
        img.cache = gencache::GenCache::from_env(&key_text);
        Ok::<_, String>(img)
    })();
    match r {
        Ok(img) => Box::into_raw(Box::new((img, t0))) as *mut c_void,
        Err(e) => {
            write_err(err, errlen, &e);
            std::ptr::null_mut()
        }
    }
}

/// Plans rank `rank`'s image at TP `nr` from the exlr8 v2 release alone (src/release.rs): the dense and vocabulary
/// files under `dense_dir`, the experts from the width files under `v2_dir` at the offsets of the index slices under
/// `slices_dir`, at the widths of the width manifest. The rank holds the pieces the layout file `layout` gives it
/// (src/layout.rs), or with NULL or "" the formulas'. Writes the image's manifest to `out_manifest`. On rank 0 it also
/// prints the form of each matrix to stderr. Returns a handle for g6l_plan_load and g6l_plan_free, or
/// NULL with a message in `err`.
///
/// # Safety
/// The strings must be NUL-terminated, `err` must hold `errlen` bytes.
#[no_mangle]
pub unsafe extern "C" fn g6l_release_plan(dense_dir: *const c_char, v2_dir: *const c_char, slices_dir: *const c_char,
                                          widths: *const c_char, nr: u32, rank: u32, qo: i32, trellis: i32,
                                          layout: *const c_char, out_manifest: *const c_char,
                                          err: *mut c_char, errlen: usize) -> *mut c_void {
    let t0 = Instant::now();
    let arg = |p, what| cstr(p).ok_or(format!("g6l_release_plan: no {what}"));
    let r = (|| {
        let kvb_fp8 = kvb_fp8()?;
        let kvb_rot = kvb_rot();
        // Pre-transpose L*.kv_b.uk when prefill does not assemble QO/pair-owner BF16 copies from L*.kv_b.uk (PF_OWN < 3).
        let kvb_uk_t = qo == 0 && gr8knobs::PF_OWN.get() < 3;
        // On TP=2 non-QO, omit duplicate prefill copies (.mx.codes/.scales and raw BF16) of q_a, kv_a, idx.wq_b,
        // idx.wk, idx.weights_proj, router.w and let prefill unpack the single full decode record (.gv) on the fly.
        let gv_only = nr == 2 && qo == 0;
        // Shard replicated decode GEMV records (.mx.gv) only when the split knob is explicitly enabled, so callers whose
        // default is split-off (e.g. m4sim) still get full decode records when unset.
        let qs_qa = !gv_only && nr > 1 && gr8knobs::QA_SPLIT.get().is_some_and(|v| v > 0);
        let qs_iq = !gv_only && nr > 1 && gr8knobs::IDXQ_SPLIT.get() == Some(true);
        let qs_mtp = nr > 1 && gr8knobs::MTP_SPLIT.get() == Some(true);
        let layout_path: Option<String> = cstr(layout);
        let layout = cstr(layout).map(|p| layout::Layout::read(&p)).transpose()?;
        let (img, table) = release::plan(&arg(dense_dir, "dense dir")?, &arg(v2_dir, "v2 dir")?, &arg(slices_dir, "slices dir")?,
                                         &arg(widths, "width manifest")?, nr as usize, rank as usize, layout.as_ref(),
                                         release::Opts { qo: qo != 0, trellis: trellis != 0, kvb_fp8, kvb_rot, kvb_uk_t,
                                                         qs_qa, qs_iq, qs_mtp, gv_only })?;
        let out = arg(out_manifest, "output manifest")?;
        std::fs::write(&out, img.manifest()).map_err(|e| format!("{out}: {e}"))?;
        if rank == 0 {
            eprintln!("# rank 0: weights from the exlr8 release, by matrix (rounded = not the release's weights):");
            for line in table.lines() {
                eprintln!("#   {line}");
            }
        }
        // GR8_GEN_CACHE (gencache.rs): the key binds the engine binary, the planned manifest and the plan inputs
        // (the release directories, TP, rank, layout and the transform options)
        let mut img = img;
        let (de, v2, sl, wd) = (arg(dense_dir, "dense dir")?, arg(v2_dir, "v2 dir")?, arg(slices_dir, "slices dir")?,
                                arg(widths, "width manifest")?);
        let lp = layout_path.clone().unwrap_or_default();
        let key_text = format!("release dense={de} v2={v2} slices={sl} widths={wd} nr={nr} rank={rank} qo={qo} trellis={trellis} \
                                kvb_fp8={kvb_fp8} kvb_rot={kvb_rot} kvb_uk_t={kvb_uk_t} qs_qa={qs_qa} qs_iq={qs_iq} qs_mtp={qs_mtp} gv_only={gv_only} layout={lp:?}\n{}\n{}", img.manifest(),
                               gencache::source_identity(&[&de, &v2, &sl, &wd, &lp]));
        img.cache = gencache::GenCache::from_env(&key_text);
        Ok::<_, String>(img)
    })();
    match r {
        Ok(img) => Box::into_raw(Box::new((img, t0))) as *mut c_void,
        Err(e) => {
            write_err(err, errlen, &e);
            std::ptr::null_mut()
        }
    }
}

/// Plans the TP=1 trellis expert image of a Drama 3 (`fish_omni`) exlr8 release directory (src/dr3.rs).
///
/// # Safety
/// `release_dir` and `manifest_name` must be valid NUL-terminated C strings; `layout` and `out_manifest` may be NULL or
/// empty; `err` must hold `errlen` bytes when non-null.
#[no_mangle]
pub unsafe extern "C" fn g6l_dr3_plan(
    release_dir: *const c_char,
    manifest_name: *const c_char,
    layout: *const c_char,
    out_manifest: *const c_char,
    err: *mut c_char,
    errlen: usize,
) -> *mut c_void {
    let t0 = Instant::now();
    let arg = |p: *const c_char, what: &str| cstr(p).ok_or_else(|| format!("g6l_dr3_plan: missing {what}"));
    let r = (|| {
        let dir = arg(release_dir, "release dir")?;
        let man = arg(manifest_name, "manifest name")?;
        let lp = cstr(layout);
        let mut img = dr3::plan(&dir, &man, lp.as_deref())?;
        if let Some(out) = cstr(out_manifest) {
            std::fs::write(&out, img.manifest()).map_err(|e| format!("{out}: {e}"))?;
        }
        let lp_str = lp.unwrap_or_default();
        let key_text = format!(
            "dr3 dir={dir} manifest={man} layout={lp_str:?}\n{}\n{}",
            img.manifest(),
            gencache::source_identity(&[&dir, &man, &lp_str])
        );
        img.cache = gencache::GenCache::from_env(&key_text);
        Ok::<_, String>(img)
    })();
    match r {
        Ok(img) => Box::into_raw(Box::new((img, t0))) as *mut c_void,
        Err(e) => {
            write_err(err, errlen, &e);
            std::ptr::null_mut()
        }
    }
}

/// Plans rank `rank` of `nr` of a Qwen3.8-Flash-Next exlr8 v2 release directory.
///
/// # Safety
/// Every C string pointer must be valid or NULL (optional `layout`); `err` must hold `errlen` bytes.
#[no_mangle]
pub unsafe extern "C" fn g6l_qw38_plan(release_dir: *const c_char, widths: *const c_char, nr: u32, rank: u32,
                                       with_mtp: i32, layout: *const c_char, out_manifest: *const c_char,
                                       err: *mut c_char, errlen: usize) -> *mut c_void {
    let t0 = Instant::now();
    let arg = |p: *const c_char, what: &str| cstr(p).ok_or_else(|| format!("g6l_qw38_plan: missing {what}"));
    let r = (|| {
        let dir = arg(release_dir, "release dir")?;
        let wd = arg(widths, "width manifest")?;
        let lp = cstr(layout);
        let mut img = qw38::plan(&dir, &wd, nr as usize, rank as usize, lp.as_deref(), with_mtp != 0)?;
        let out = arg(out_manifest, "output manifest")?;
        std::fs::write(&out, img.manifest()).map_err(|e| format!("{out}: {e}"))?;
        let lp_str = lp.unwrap_or_default();
        let key_text = format!("qw38 dir={dir} widths={wd} nr={nr} rank={rank} mtp={with_mtp} layout={lp_str:?}\n{}\n{}",
                               img.manifest(), gencache::source_identity(&[&dir, &wd, &lp_str]));
        img.cache = gencache::GenCache::from_env(&key_text);
        Ok::<_, String>(img)
    })();
    match r {
        Ok(img) => Box::into_raw(Box::new((img, t0))) as *mut c_void,
        Err(e) => {
            write_err(err, errlen, &e);
            std::ptr::null_mut()
        }
    }
}

/// Plans rank `rank` of `nr` of a Tencent Hy4-flash exlr8 v2 release directory.
///
/// # Safety
/// Every C string pointer must be valid; `err` must hold `errlen` bytes.
#[no_mangle]
pub unsafe extern "C" fn g6l_hy4_plan_part(release_dir: *const c_char, widths: *const c_char, nr: u32, rank: u32, part: u32,
                                           out_manifest: *const c_char, err: *mut c_char, errlen: usize) -> *mut c_void {
    let t0 = Instant::now();
    let arg = |p: *const c_char, what: &str| cstr(p).ok_or_else(|| format!("g6l_hy4_plan_part: missing {what}"));
    let r = (|| {
        let dir = arg(release_dir, "release dir")?;
        let wd = if part == 3 { String::new() } else { arg(widths, "width manifest")? };
        let mut img = hy4::plan_part(&dir, &wd, nr as usize, rank as usize, part)?;
        let out = arg(out_manifest, "output manifest")?;
        std::fs::write(&out, img.manifest()).map_err(|e| format!("{out}: {e}"))?;
        let key_text = format!("hy4 part={part} dir={dir} widths={wd} nr={nr} rank={rank}\n{}\n{}",
                               img.manifest(), gencache::source_identity(&[&dir, &wd]));
        img.cache = gencache::GenCache::from_env(&key_text);
        Ok::<_, String>(img)
    })();
    match r {
        Ok(img) => Box::into_raw(Box::new((img, t0))) as *mut c_void,
        Err(e) => {
            write_err(err, errlen, &e);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn g6l_hy4_plan(release_dir: *const c_char, widths: *const c_char, nr: u32, rank: u32,
                                      out_manifest: *const c_char, err: *mut c_char, errlen: usize) -> *mut c_void {
    let t0 = Instant::now();
    let arg = |p: *const c_char, what: &str| cstr(p).ok_or_else(|| format!("g6l_hy4_plan: missing {what}"));
    let r = (|| {
        let dir = arg(release_dir, "release dir")?;
        let wd = arg(widths, "width manifest")?;
        let mut img = hy4::plan(&dir, &wd, nr as usize, rank as usize)?;
        let out = arg(out_manifest, "output manifest")?;
        std::fs::write(&out, img.manifest()).map_err(|e| format!("{out}: {e}"))?;
        let key_text = format!("hy4 dir={dir} widths={wd} nr={nr} rank={rank}\n{}\n{}",
                               img.manifest(), gencache::source_identity(&[&dir, &wd]));
        img.cache = gencache::GenCache::from_env(&key_text);
        Ok::<_, String>(img)
    })();
    match r {
        Ok(img) => Box::into_raw(Box::new((img, t0))) as *mut c_void,
        Err(e) => {
            write_err(err, errlen, &e);
            std::ptr::null_mut()
        }
    }
}

/// Plans rank `rank` of `nr` of an ERNIE-5.5-Flash-Preview exlr8 release directory (split `part` 0..=4).
///
/// # Safety
/// Every C string pointer must be valid; `err` must hold `errlen` bytes.
#[no_mangle]
pub unsafe extern "C" fn g6l_ernie55_plan_part(release_dir: *const c_char, widths: *const c_char, nr: u32, rank: u32, part: u32,
                                               out_manifest: *const c_char, err: *mut c_char, errlen: usize) -> *mut c_void {
    let t0 = Instant::now();
    let arg = |p: *const c_char, what: &str| cstr(p).ok_or_else(|| format!("g6l_ernie55_plan_part: missing {what}"));
    let r = (|| {
        let dir = arg(release_dir, "release dir")?;
        let wd = if part == 2 { String::new() } else { arg(widths, "width manifest")? };
        let mut img = ernie55::plan_part(&dir, &wd, nr as usize, rank as usize, part)?;
        let out = arg(out_manifest, "output manifest")?;
        std::fs::write(&out, img.manifest()).map_err(|e| format!("{out}: {e}"))?;
        let key_text = format!("ernie55 part={part} dir={dir} widths={wd} nr={nr} rank={rank}\n{}\n{}",
                               img.manifest(), gencache::source_identity(&[&dir, &wd]));
        img.cache = gencache::GenCache::from_env(&key_text);
        Ok::<_, String>(img)
    })();
    match r {
        Ok(img) => Box::into_raw(Box::new((img, t0))) as *mut c_void,
        Err(e) => {
            write_err(err, errlen, &e);
            std::ptr::null_mut()
        }
    }
}

/// Plans rank `rank` of `nr` of an ERNIE-5.5-Flash-Preview exlr8 release directory (full resident image).
///
/// # Safety
/// Every C string pointer must be valid; `err` must hold `errlen` bytes.
#[no_mangle]
pub unsafe extern "C" fn g6l_ernie55_plan(release_dir: *const c_char, widths: *const c_char, nr: u32, rank: u32,
                                          out_manifest: *const c_char, err: *mut c_char, errlen: usize) -> *mut c_void {
    g6l_ernie55_plan_part(release_dir, widths, nr, rank, 0, out_manifest, err, errlen)
}

/// Loads an image g6l_v2_plan planned. The stats count time from the plan call. Returns 0, or 1 with a message in
/// `err`.
///
/// # Safety
/// `h` must come from g6l_v2_plan or g6l_release_plan and be loaded once; `sink`, `stats` and `err` as for g6l_load.
#[no_mangle]
pub unsafe extern "C" fn g6l_plan_load(h: *mut c_void, sink: *const G6lSink, stats: *mut G6lStats, err: *mut c_char,
                                       errlen: usize) -> i32 {
    let (img, t0) = &mut *(h as *mut (v2plan::V2Image, Instant));
    let plan = std::mem::replace(&mut img.plan, Plan::empty());
    let cache = img.cache.as_ref();
    match run(plan, img.bytes, &*sink, *t0, cache) {
        Ok(s) => {
            *stats = s;
            0
        }
        Err(e) => write_err(err, errlen, &e),
    }
}

/// Loads only image bytes intersecting `keep[0..nkeep)` from a planned image through `sink` (EL3 #151 Stage 3 delta
/// piece-prefetch). Chunks and source ranges outside `keep` are skipped without reading from storage or invoking `sink`.
///
/// # Safety
/// `h` must come from g6l_v2_plan or g6l_release_plan and be loaded once; `keep` must point to `nkeep` extents.
#[no_mangle]
pub unsafe extern "C" fn g6l_plan_load_ranges(h: *mut c_void, keep: *const G6lExtent, nkeep: usize,
                                              sink: *const G6lSink, stats: *mut G6lStats,
                                              err: *mut c_char, errlen: usize) -> i32 {
    let (img, t0) = &mut *(h as *mut (v2plan::V2Image, Instant));
    let ext = if nkeep == 0 { &[][..] } else { std::slice::from_raw_parts(keep, nkeep) };
    let mut plan = std::mem::replace(&mut img.plan, Plan::empty());
    if let Err(e) = plan.restrict(ext) {
        return write_err(err, errlen, &e);
    }
    let cache = img.cache.as_ref();
    let mode = if gr8knobs::LOAD_MODE.get() == "mmap" { Mode::Mmap } else { Mode::Read };
    let threads = gr8knobs::LOAD_THREADS.get() as usize;
    let chunk = (gr8knobs::LOAD_CHUNK_MB.get() as u64) << 20;
    let merge = match gr8knobs::LOAD_MERGE_KB.get() {
        0 => None,
        kb => Some(kb as u64 * 1024),
    };
    match run_cfg(plan, img.bytes, &*sink, *t0, cache, mode, threads, chunk, merge, true) {
        Ok(s) => {
            *stats = s;
            0
        }
        Err(e) => write_err(err, errlen, &e),
    }
}

/// Creates a layout-to-layout piece-delta resolver (EL3 #151 Stage 3).
///
/// # Safety
/// Paths are NUL-terminated or NULL; `err` holds `errlen` bytes.
#[no_mangle]
pub unsafe extern "C" fn g6l_delta_new(old_layout: *const c_char, old_nr: u32, old_rank: u32,
                                       new_layout: *const c_char, new_nr: u32, new_rank: u32,
                                       err: *mut c_char, errlen: usize) -> *mut c_void {
    let op = cstr(old_layout);
    let np = cstr(new_layout);
    match layout::DeltaPlan::new(op.as_deref(), old_nr as usize, old_rank as usize,
                                 np.as_deref(), new_nr as usize, new_rank as usize) {
        Ok(d) => Box::into_raw(Box::new(d)) as *mut c_void,
        Err(e) => {
            write_err(err, errlen, &e);
            std::ptr::null_mut()
        }
    }
}

/// Queries the piece delta for MoE `(layer, expert)` on this rank.
///
/// # Safety
/// `delta` must come from `g6l_delta_new`; output buffers must hold at least 16 entries each.
#[no_mangle]
pub unsafe extern "C" fn g6l_delta_halves(delta: *const c_void, layer: u32, expert: u32,
                                          kept_old: *mut u8, kept_new: *mut u8, n_kept: *mut u32,
                                          added: *mut u8, n_added: *mut u32,
                                          dropped: *mut u8, n_dropped: *mut u32,
                                          err: *mut c_char, errlen: usize) -> i32 {
    if delta.is_null() {
        return write_err(err, errlen, "g6l_delta_halves: null delta handle");
    }
    let dp = &*(delta as *const layout::DeltaPlan);
    match dp.halves(layer as usize, expert as usize) {
        Ok(d) => {
            for (i, &(ob, nb)) in d.kept.iter().enumerate() {
                if !kept_old.is_null() { *kept_old.add(i) = ob; }
                if !kept_new.is_null() { *kept_new.add(i) = nb; }
            }
            if !n_kept.is_null() { *n_kept = d.kept.len() as u32; }
            for (i, &nb) in d.added.iter().enumerate() {
                if !added.is_null() { *added.add(i) = nb; }
            }
            if !n_added.is_null() { *n_added = d.added.len() as u32; }
            for (i, &ob) in d.dropped.iter().enumerate() {
                if !dropped.is_null() { *dropped.add(i) = ob; }
            }
            if !n_dropped.is_null() { *n_dropped = d.dropped.len() as u32; }
            0
        }
        Err(e) => write_err(err, errlen, &e),
    }
}

/// Frees a `g6l_delta_new` handle.
///
/// # Safety
/// `delta` must come from `g6l_delta_new` and not be used again.
#[no_mangle]
pub unsafe extern "C" fn g6l_delta_free(delta: *mut c_void) {
    if !delta.is_null() {
        drop(Box::from_raw(delta as *mut layout::DeltaPlan));
    }
}

/// Image bytes `a..a + buf.len()` of a segment plan (g6l_v2_plan, g6l_release_plan), one range at a time: files opened
/// per call, computed ranges computed and dropped.
pub fn read_range(plan: &Plan, a: u64, buf: &mut [u8]) -> Result<(), String> {
    let b = a + buf.len() as u64;
    buf.fill(0);
    for s in plan.sources(a, b) {
        let (x, y) = (s.pack_off.max(a), (s.pack_off + s.nbytes).min(b));
        let dst = &mut buf[(x - a) as usize..(y - a) as usize];
        let (lo, hi) = ((x - s.pack_off) as usize, (y - s.pack_off) as usize);
        let file = || File::open(&plan.files[s.file]).map_err(|e| format!("{}: {e}", plan.files[s.file]));
        match s.op {
            Op::Copy => read_exact_at(&file()?, dst, s.file_off + lo as u64).map_err(|e| format!("{}: {e}", plan.files[s.file]))?,
            Op::Mem => dst.copy_from_slice(&plan.mems[s.file][lo..hi]),
            Op::Gen => dst.copy_from_slice(&plan.gens[s.file].compute()?[lo..hi]),
            Op::Item128 { hidden } => {
                let n = s.nbytes as usize;
                let (mut half, mut perm) = (vec![0u8; n], vec![0u8; n]);
                read_exact_at(&file()?, &mut half, s.file_off).map_err(|e| format!("{}: {e}", plan.files[s.file]))?;
                plan::item128_to_g6_geometry(&half, &mut perm, hidden);
                dst.copy_from_slice(&perm[lo..hi]);
            }
        }
    }
    Ok(())
}

/// Reads image bytes `off..off + n` of a planned image into `dst` (m4sim's per-tensor loads). Returns 0, or 1 with a
/// message in `err`.
///
/// # Safety
/// `h` must come from g6l_v2_plan or g6l_release_plan, before g6l_plan_load. `dst` must hold `n` bytes, `err` `errlen`.
#[no_mangle]
pub unsafe extern "C" fn g6l_plan_read(h: *mut c_void, off: u64, n: u64, dst: *mut c_void, err: *mut c_char,
                                       errlen: usize) -> i32 {
    let (img, _) = &*(h as *const (v2plan::V2Image, Instant));
    let buf = std::slice::from_raw_parts_mut(dst as *mut u8, n as usize);
    match read_range(&img.plan, off, buf) {
        Ok(()) => 0,
        Err(e) => write_err(err, errlen, &e),
    }
}

/// Frees a g6l_v2_plan handle.
///
/// # Safety
/// `h` must come from g6l_v2_plan or g6l_release_plan and must not be used again.
#[no_mangle]
pub unsafe extern "C" fn g6l_plan_free(h: *mut c_void) {
    if !h.is_null() {
        drop(Box::from_raw(h as *mut (v2plan::V2Image, Instant)));
    }
}

/// C-ABI descriptor for one component tensor of an `EmbedItem` (e.g. `trellis`/`suh`/`svh`, `fp8`/`scale`, or `raw`).
#[repr(C)]
pub struct G6lEmbedComp {
    pub suffix: *const c_char,
    pub dtype: *const c_char,
    pub nbytes: u64,
    pub ndim: u32,
    pub shape: [u64; embed_plan::MAX_SHAPE_DIMS],
}

/// C-ABI descriptor for one HF matrix or raw tensor in a multi-group exlr8 dense release.
#[repr(C)]
pub struct G6lEmbedItem {
    pub hf_name: *const c_char,
    pub dtype: *const c_char,
    pub is_matrix: i32,
    pub fmt: i32,
    pub side: i32,
    pub k: i32,
    pub unit: i32,
    pub ndim: u32,
    pub shape: [u64; embed_plan::MAX_SHAPE_DIMS],
    pub ncomp: u32,
    pub comps: [G6lEmbedComp; embed_plan::MAX_COMPONENTS],
}

/// Opens a multi-group exlr8 dense release (`qwen3_vl`, `embedding_gemma2`, `glm`) for `g6embed`.
/// Verifies every matrix's XXH64 checksum when `verify_checksums != 0`.
///
/// # Safety
/// `release_dir` must be a valid NUL-terminated C string; `err` must hold `errlen` bytes when non-null.
#[no_mangle]
pub unsafe extern "C" fn g6l_embed_open(
    release_dir: *const c_char,
    verify_checksums: i32,
    err: *mut c_char,
    errlen: usize,
) -> *mut c_void {
    if release_dir.is_null() {
        write_err(err, errlen, "g6l_embed_open: null release_dir");
        return std::ptr::null_mut();
    }
    let dir = match CStr::from_ptr(release_dir).to_str() {
        Ok(s) => s,
        Err(_) => {
            write_err(err, errlen, "g6l_embed_open: non-UTF-8 release_dir");
            return std::ptr::null_mut();
        }
    };
    match embed_plan::EmbedRelease::open(dir, verify_checksums != 0) {
        Ok(rel) => Box::into_raw(Box::new(rel)) as *mut c_void,
        Err(e) => {
            write_err(err, errlen, &e);
            std::ptr::null_mut()
        }
    }
}

/// Returns the discovered profile name (`"qwen3_vl"`, `"embedding_gemma2"`, `"glm"`).
///
/// # Safety
/// `h` must come from `g6l_embed_open`.
#[no_mangle]
pub unsafe extern "C" fn g6l_embed_profile(h: *const c_void) -> *const c_char {
    if h.is_null() {
        return std::ptr::null();
    }
    let rel = &*(h as *const embed_plan::EmbedRelease);
    rel.profile.as_ptr()
}

/// Returns the number of HF items (matrices + copied raw tensors) in the release.
///
/// # Safety
/// `h` must come from `g6l_embed_open`.
#[no_mangle]
pub unsafe extern "C" fn g6l_embed_item_count(h: *const c_void) -> usize {
    if h.is_null() {
        return 0;
    }
    let rel = &*(h as *const embed_plan::EmbedRelease);
    rel.items.len()
}

/// Populates `*out` with metadata for item `idx`. Returned string pointers stay valid until `g6l_embed_close(h)`.
///
/// # Safety
/// `h` must come from `g6l_embed_open`; `out` must be non-null.
#[no_mangle]
pub unsafe extern "C" fn g6l_embed_item_info(h: *const c_void, idx: usize, out: *mut G6lEmbedItem) -> i32 {
    if h.is_null() || out.is_null() {
        return 1;
    }
    let rel = &*(h as *const embed_plan::EmbedRelease);
    let Some(item) = rel.items.get(idx) else {
        return 1;
    };
    let empty_comp = || G6lEmbedComp {
        suffix: std::ptr::null(),
        dtype: std::ptr::null(),
        nbytes: 0,
        ndim: 0,
        shape: [0; embed_plan::MAX_SHAPE_DIMS],
    };
    let mut comps = [empty_comp(), empty_comp(), empty_comp()];
    for (i, c) in item.components.iter().take(embed_plan::MAX_COMPONENTS).enumerate() {
        comps[i] = G6lEmbedComp {
            suffix: c.suffix.as_ptr(),
            dtype: c.dtype.as_ptr(),
            nbytes: c.nbytes,
            ndim: c.ndim,
            shape: c.shape,
        };
    }
    *out = G6lEmbedItem {
        hf_name: item.hf_name.as_ptr(),
        dtype: item.dtype.as_ptr(),
        is_matrix: i32::from(item.is_matrix),
        fmt: item.fmt,
        side: item.side,
        k: item.k,
        unit: item.unit,
        ndim: item.ndim,
        shape: item.shape,
        ncomp: item.components.len().min(embed_plan::MAX_COMPONENTS) as u32,
        comps,
    };
    0
}

/// Reads component `comp` of item `idx` into `dst[..dst_bytes]` via `pread` (64K-page safe, no mmap).
///
/// # Safety
/// `h` must come from `g6l_embed_open`; `dst` must hold `dst_bytes` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn g6l_embed_read_component(
    h: *const c_void,
    idx: usize,
    comp: usize,
    dst: *mut c_void,
    dst_bytes: usize,
    err: *mut c_char,
    errlen: usize,
) -> i32 {
    if h.is_null() || (dst.is_null() && dst_bytes > 0) {
        return write_err(err, errlen, "g6l_embed_read_component: null argument");
    }
    let rel = &*(h as *const embed_plan::EmbedRelease);
    let buf = if dst_bytes == 0 {
        &mut []
    } else {
        std::slice::from_raw_parts_mut(dst as *mut u8, dst_bytes)
    };
    match rel.read_component(idx, comp, buf) {
        Ok(()) => 0,
        Err(e) => write_err(err, errlen, &e),
    }
}

/// Decodes quantized matrix item `idx` into row-major BF16 bytes `[out, inp]` in `dst[..dst_bytes]`.
///
/// # Safety
/// `h` must come from `g6l_embed_open`; `dst` must hold `out * inp * 2` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn g6l_embed_decode_bf16(
    h: *const c_void,
    idx: usize,
    dst: *mut c_void,
    dst_bytes: usize,
    threads: u32,
    err: *mut c_char,
    errlen: usize,
) -> i32 {
    if h.is_null() || (dst.is_null() && dst_bytes > 0) {
        return write_err(err, errlen, "g6l_embed_decode_bf16: null argument");
    }
    let rel = &*(h as *const embed_plan::EmbedRelease);
    let buf = if dst_bytes == 0 {
        &mut []
    } else {
        std::slice::from_raw_parts_mut(dst as *mut u8, dst_bytes)
    };
    match rel.decode_bf16(idx, buf, threads as usize) {
        Ok(()) => 0,
        Err(e) => write_err(err, errlen, &e),
    }
}

/// Frees a handle returned by `g6l_embed_open`.
///
/// # Safety
/// `h` must come from `g6l_embed_open` and must not be used again.
#[no_mangle]
pub unsafe extern "C" fn g6l_embed_close(h: *mut c_void) {
    if !h.is_null() {
        drop(Box::from_raw(h as *mut embed_plan::EmbedRelease));
    }
}

/// Opens a Drama 3 (`fish_omni`) TTS release directory for `g6tts`.
/// `manifest_name` may be NULL or "" when experts are stored in dense `FP8_BLOCK` files (`dev-ref`).
///
/// # Safety
/// `release_dir` must be a valid NUL-terminated C string; `manifest_name` may be NULL; `err` holds `errlen` bytes.
#[no_mangle]
pub unsafe extern "C" fn g6l_tts_open(
    release_dir: *const c_char,
    manifest_name: *const c_char,
    verify_checksums: i32,
    err: *mut c_char,
    errlen: usize,
) -> *mut c_void {
    if release_dir.is_null() {
        write_err(err, errlen, "g6l_tts_open: null release_dir");
        return std::ptr::null_mut();
    }
    let dir = match CStr::from_ptr(release_dir).to_str() {
        Ok(s) => s,
        Err(_) => {
            write_err(err, errlen, "g6l_tts_open: non-UTF-8 release_dir");
            return std::ptr::null_mut();
        }
    };
    let manifest = cstr(manifest_name);
    match tts_plan::TtsRelease::open(dir, manifest.as_deref(), verify_checksums != 0) {
        Ok(rel) => Box::into_raw(Box::new(rel)) as *mut c_void,
        Err(e) => {
            write_err(err, errlen, &e);
            std::ptr::null_mut()
        }
    }
}

/// Returns the discovered dense profile name (e.g. `"fish_omni"`).
///
/// # Safety
/// `h` must come from `g6l_tts_open`.
#[no_mangle]
pub unsafe extern "C" fn g6l_tts_profile(h: *const c_void) -> *const c_char {
    if h.is_null() {
        return std::ptr::null();
    }
    let rel = &*(h as *const tts_plan::TtsRelease);
    rel.embed.profile.as_ptr()
}

/// Returns the number of dense/vocab items discovered in the TTS release.
///
/// # Safety
/// `h` must come from `g6l_tts_open`.
#[no_mangle]
pub unsafe extern "C" fn g6l_tts_dense_item_count(h: *const c_void) -> usize {
    if h.is_null() {
        return 0;
    }
    let rel = &*(h as *const tts_plan::TtsRelease);
    rel.embed.items.len()
}

/// Populates `*out` with metadata for dense item `idx` (same struct as `g6l_embed_item_info`).
///
/// # Safety
/// `h` must come from `g6l_tts_open`; `out` must be non-null.
#[no_mangle]
pub unsafe extern "C" fn g6l_tts_dense_item_info(h: *const c_void, idx: usize, out: *mut G6lEmbedItem) -> i32 {
    if h.is_null() || out.is_null() {
        return 1;
    }
    let rel = &*(h as *const tts_plan::TtsRelease);
    g6l_embed_item_info(&rel.embed as *const embed_plan::EmbedRelease as *const c_void, idx, out)
}

/// Reads raw component `comp` of dense item `idx` via `pread`.
///
/// # Safety
/// `h` must come from `g6l_tts_open`; `dst` must hold `dst_bytes` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn g6l_tts_dense_read_component(
    h: *const c_void,
    idx: usize,
    comp: usize,
    dst: *mut c_void,
    dst_bytes: usize,
    err: *mut c_char,
    errlen: usize,
) -> i32 {
    if h.is_null() {
        return write_err(err, errlen, "g6l_tts_dense_read_component: null handle");
    }
    let rel = &*(h as *const tts_plan::TtsRelease);
    g6l_embed_read_component(
        &rel.embed as *const embed_plan::EmbedRelease as *const c_void,
        idx,
        comp,
        dst,
        dst_bytes,
        err,
        errlen,
    )
}

/// Decodes dense matrix item `idx` into row-major BF16 bytes `[out, inp]`.
///
/// # Safety
/// `h` must come from `g6l_tts_open`; `dst` must hold `out * inp * 2` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn g6l_tts_dense_decode_bf16(
    h: *const c_void,
    idx: usize,
    dst: *mut c_void,
    dst_bytes: usize,
    threads: u32,
    err: *mut c_char,
    errlen: usize,
) -> i32 {
    if h.is_null() {
        return write_err(err, errlen, "g6l_tts_dense_decode_bf16: null handle");
    }
    let rel = &*(h as *const tts_plan::TtsRelease);
    g6l_embed_decode_bf16(
        &rel.embed as *const embed_plan::EmbedRelease as *const c_void,
        idx,
        dst,
        dst_bytes,
        threads,
        err,
        errlen,
    )
}

/// Decodes dense matrix item `idx` into row-major FP16 bytes `[out, inp]`.
///
/// # Safety
/// `h` must come from `g6l_tts_open`; `dst` must hold `out * inp * 2` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn g6l_tts_dense_decode_f16(
    h: *const c_void,
    idx: usize,
    dst: *mut c_void,
    dst_bytes: usize,
    threads: u32,
    err: *mut c_char,
    errlen: usize,
) -> i32 {
    if h.is_null() || (dst.is_null() && dst_bytes > 0) {
        return write_err(err, errlen, "g6l_tts_dense_decode_f16: null argument");
    }
    let rel = &*(h as *const tts_plan::TtsRelease);
    let buf = if dst_bytes == 0 {
        &mut []
    } else {
        std::slice::from_raw_parts_mut(dst as *mut u8, dst_bytes)
    };
    match rel.embed.decode_f16(idx, buf, threads as usize) {
        Ok(()) => 0,
        Err(e) => write_err(err, errlen, &e),
    }
}

/// Decodes dense matrix item `idx` into row-major FP32 bytes `[out, inp]`.
///
/// # Safety
/// `h` must come from `g6l_tts_open`; `dst` must hold `out * inp * 4` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn g6l_tts_dense_decode_f32(
    h: *const c_void,
    idx: usize,
    dst: *mut c_void,
    dst_bytes: usize,
    threads: u32,
    err: *mut c_char,
    errlen: usize,
) -> i32 {
    if h.is_null() || (dst.is_null() && dst_bytes > 0) {
        return write_err(err, errlen, "g6l_tts_dense_decode_f32: null argument");
    }
    let rel = &*(h as *const tts_plan::TtsRelease);
    let buf = if dst_bytes == 0 {
        &mut []
    } else {
        std::slice::from_raw_parts_mut(dst as *mut u8, dst_bytes)
    };
    match rel.embed.decode_f32(idx, buf, threads as usize) {
        Ok(()) => 0,
        Err(e) => write_err(err, errlen, &e),
    }
}

/// Returns the expert store kind for `layer`: 0 = FP8_BLOCK dense records, 1 = trellis, -1 = none.
///
/// # Safety
/// `h` must come from `g6l_tts_open`.
#[no_mangle]
pub unsafe extern "C" fn g6l_tts_expert_store(h: *const c_void, layer: u32) -> i32 {
    if h.is_null() {
        return -1;
    }
    let rel = &*(h as *const tts_plan::TtsRelease);
    rel.expert_store(layer as usize)
}

/// Decodes expert `expert` (0..n_routed-1, or n_routed for shared) projection `proj` (0=gate, 1=up, 2=down)
/// of `layer` to row-major FP16 `[out, inp]` bytes in `dst`.
///
/// # Safety
/// `h` must come from `g6l_tts_open`; `dst` must hold `out * inp * 2` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn g6l_tts_expert_decode_f16(
    h: *const c_void,
    layer: u32,
    expert: u32,
    proj: u32,
    dst: *mut c_void,
    dst_bytes: usize,
    err: *mut c_char,
    errlen: usize,
) -> i32 {
    if h.is_null() || (dst.is_null() && dst_bytes > 0) {
        return write_err(err, errlen, "g6l_tts_expert_decode_f16: null argument");
    }
    let rel = &*(h as *const tts_plan::TtsRelease);
    let buf = if dst_bytes == 0 {
        &mut []
    } else {
        std::slice::from_raw_parts_mut(dst as *mut u8, dst_bytes)
    };
    match rel.expert_decode_f16(layer as usize, expert as usize, proj as usize, buf) {
        Ok(()) => 0,
        Err(e) => write_err(err, errlen, &e),
    }
}

/// Reads raw FP8_BLOCK bytes (`fp8` U8 + `scale` F32) for a store-0 expert projection.
///
/// # Safety
/// `h` must come from `g6l_tts_open`; `dst_fp8` and `dst_scale` must be writable buffers of exact component sizes.
#[no_mangle]
pub unsafe extern "C" fn g6l_tts_expert_read_fp8(
    h: *const c_void,
    layer: u32,
    expert: u32,
    proj: u32,
    dst_fp8: *mut c_void,
    fp8_bytes: usize,
    dst_scale: *mut c_void,
    scale_bytes: usize,
    err: *mut c_char,
    errlen: usize,
) -> i32 {
    if h.is_null() || (dst_fp8.is_null() && fp8_bytes > 0) || (dst_scale.is_null() && scale_bytes > 0) {
        return write_err(err, errlen, "g6l_tts_expert_read_fp8: null argument");
    }
    let rel = &*(h as *const tts_plan::TtsRelease);
    let b_fp8 = if fp8_bytes == 0 {
        &mut []
    } else {
        std::slice::from_raw_parts_mut(dst_fp8 as *mut u8, fp8_bytes)
    };
    let b_sc = if scale_bytes == 0 {
        &mut []
    } else {
        std::slice::from_raw_parts_mut(dst_scale as *mut u8, scale_bytes)
    };
    match rel.expert_read_fp8(layer as usize, expert as usize, proj as usize, b_fp8, b_sc) {
        Ok(()) => 0,
        Err(e) => write_err(err, errlen, &e),
    }
}

/// Frees a handle returned by `g6l_tts_open`.
///
/// # Safety
/// `h` must come from `g6l_tts_open` and must not be used again.
#[no_mangle]
pub unsafe extern "C" fn g6l_tts_close(h: *mut c_void) {
    if !h.is_null() {
        drop(Box::from_raw(h as *mut tts_plan::TtsRelease));
    }
}

unsafe fn write_err(err: *mut c_char, errlen: usize, msg: &str) -> i32 {
    if !err.is_null() && errlen > 0 {
        let n = msg.len().min(errlen - 1);
        std::ptr::copy_nonoverlapping(msg.as_ptr(), err as *mut u8, n);
        *err.add(n) = 0;
    }
    1
}

#[cfg(test)]
mod tests {
    use super::*;
    use plan::Seg;

    struct Img {
        bytes: Mutex<Vec<u8>>,
        staging: usize,
    }
    extern "C" fn alloc(ctx: *mut c_void, n: usize) -> *mut c_void {
        let img = unsafe { &*(ctx as *const Img) };
        assert_eq!(n, img.staging);
        unsafe { std::alloc::alloc(std::alloc::Layout::from_size_align(n, 4096).unwrap()) as *mut c_void }
    }
    extern "C" fn free(ctx: *mut c_void, p: *mut c_void) {
        let img = unsafe { &*(ctx as *const Img) };
        unsafe { std::alloc::dealloc(p as *mut u8, std::alloc::Layout::from_size_align(img.staging, 4096).unwrap()) }
    }
    extern "C" fn copy(ctx: *mut c_void, _w: i32, dst: u64, src: *const c_void, n: usize) -> i32 {
        let img = unsafe { &*(ctx as *const Img) };
        let s = unsafe { std::slice::from_raw_parts(src as *const u8, n) };
        img.bytes.lock().unwrap()[dst as usize..dst as usize + n].copy_from_slice(s);
        0
    }

    /// Two source files; Copy and Item128 ranges at shuffled file offsets with gaps, of aligned and odd sizes, laid
    /// out in the image across chunk boundaries. Returns the files and the segments (image order).
    fn fixture(dir: &std::path::Path) -> (Vec<String>, Vec<(u64, u64, Op, usize, u64)>, u64) {
        let mut x = 0x9e3779b97f4a7c15u64;
        let mut rnd = |m: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % m
        };
        let mut files = Vec::new();
        for f in 0..2 {
            let p = dir.join(format!("src{f}"));
            let data: Vec<u8> = (0..4u64 << 20).map(|i| (i.wrapping_mul(2654435761) >> 7) as u8 ^ f as u8).collect();
            std::fs::write(&p, data).unwrap();
            files.push(p.to_str().unwrap().to_string());
        }
        // file pieces: slots of 64 KB in each file, handed out in a shuffled order
        let mut slots: Vec<(usize, u64)> = (0..2).flat_map(|f| (0..64u64).map(move |k| (f, k * 65536))).collect();
        for i in (1..slots.len()).rev() {
            slots.swap(i, rnd(i as u64 + 1) as usize);
        }
        let mut segs = Vec::new();
        let mut at = 0u64;
        for (f, slot) in slots {
            at += [0, 4096, 1000, 0][rnd(4) as usize];
            let (n, op) = if rnd(3) == 0 { (3072 * (1 + rnd(4)), Op::Item128 { hidden: 128 }) } else {
                ([4096, 65536, 12345, 40000][rnd(4) as usize], Op::Copy) };
            let off = slot + [0, 512, 4096][rnd(3) as usize];
            segs.push((at, n, op, f, off));
            at += n;
        }
        (files, segs, at + 777)
    }

    fn plan_of(files: &[String], segs: &[(u64, u64, Op, usize, u64)], bytes: u64) -> Plan {
        let s = segs.iter().map(|&(pack_off, nbytes, op, file, file_off)| Seg { pack_off, nbytes, op, file_off, file }).collect();
        Plan::from_segs(files.to_vec(), s, Vec::new(), Vec::new(), bytes).unwrap()
    }

    #[test]
    fn aligned_buf_try_new_reports_a_failed_allocation() {
        assert!(sys::AlignedBuf::try_new(isize::MAX as usize).is_none());
        assert!(sys::AlignedBuf::try_new(usize::MAX).is_none());
        let mut b = sys::AlignedBuf::try_new(5000).unwrap();
        assert_eq!(b.slice(8192).len(), 8192);
    }

    #[test]
    fn merged_reads_load_the_same_image() {
        let dir = std::env::temp_dir().join(format!("g6load-merge-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (files, segs, bytes) = fixture(&dir);
        let mut want = vec![0u8; bytes as usize];
        read_range(&plan_of(&files, &segs, bytes), 0, &mut want).unwrap();
        for (merge, threads, chunk) in [(None, 3, 65536), (Some(0), 3, 65536), (Some(4096), 2, 65536),
                                        (Some(1 << 20), 4, 65536), (Some(1 << 20), 1, 1 << 20), (Some(0), 3, 4096)] {
            let img = Img { bytes: Mutex::new(vec![0xAA; bytes as usize]), staging: chunk as usize };
            let sink = G6lSink { ctx: &img as *const Img as *mut c_void, alloc_staging: alloc, free_staging: free, copy };
            let st = run_cfg(plan_of(&files, &segs, bytes), bytes, &sink, Instant::now(), None, Mode::Read, threads,
                             chunk, merge, false).unwrap();
            let got = img.bytes.into_inner().unwrap();
            assert!(got == want, "merge {merge:?} threads {threads} chunk {chunk}: image differs");
            let need: u64 = segs.iter().map(|s| s.1).sum();
            // an Item128 range is read whole in each chunk it crosses, so both ways read at least the ranges' bytes
            assert!(st.read_bytes >= need, "merge {merge:?}: read {} of {need}", st.read_bytes);
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn compacted_copies_load_the_same_image() {
        let dir = std::env::temp_dir().join(format!("g6load-compact-{}", std::process::id()));
        let cdir = dir.join("compact");
        std::fs::create_dir_all(&cdir).unwrap();
        let (files, segs, bytes) = fixture(&dir);
        let mut want = vec![0u8; bytes as usize];
        read_range(&plan_of(&files, &segs, bytes), 0, &mut want).unwrap();
        // compact src0 only, and only its ranges in image order 0, 2, 4, ...: the others stay on the source
        let src = std::fs::read(&files[0]).unwrap();
        let mut runs: Vec<(u64, u64)> = segs.iter().enumerate().filter(|(i, s)| s.3 == 0 && i % 2 == 0)
            .map(|(_, s)| (s.4, s.1)).collect();
        runs.sort_unstable();
        // overlapping ranges share one run, as a real compaction writes them
        let mut union: Vec<(u64, u64)> = Vec::new();
        for (o, n) in runs.iter().copied() {
            match union.last_mut() {
                Some(u) if o <= u.0 + u.1 => u.1 = u.1.max(o + n - u.0),
                _ => union.push((o, n)),
            }
        }
        let nmoved = runs.len();
        let runs = union;
        let (mut packed, mut map) = (Vec::new(), format!("g6map-v1 {}\n", src.len()));
        for (o, n) in &runs {
            map += &format!("{o} {n} {}\n", packed.len());
            packed.extend_from_slice(&src[*o as usize..(*o + *n) as usize]);
        }
        std::fs::write(cdir.join("src0"), &packed).unwrap();
        std::fs::write(cdir.join("src0.g6map"), &map).unwrap();
        for (mode, merge) in [(Mode::Read, None), (Mode::Read, Some(0)), (Mode::Read, Some(1 << 20)),
                              (Mode::Mmap, None)] {
            let mut p = plan_of(&files, &segs, bytes);
            let (nf, moved, left) = p.remap_compact(cdir.to_str().unwrap()).unwrap();
            assert_eq!((nf, moved, moved + left), (1, nmoved, segs.iter().filter(|s| s.3 == 0).count()));
            assert!(left > 0);
            let img = Img { bytes: Mutex::new(vec![0xAA; bytes as usize]), staging: 65536 };
            let sink = G6lSink { ctx: &img as *const Img as *mut c_void, alloc_staging: alloc, free_staging: free, copy };
            run_cfg(p, bytes, &sink, Instant::now(), None, mode, 3, 65536, merge, false).unwrap();
            assert!(img.bytes.into_inner().unwrap() == want, "merge {merge:?}: image differs");
        }
        // Every run is checked, not just the last: overflow, source bounds, copy bounds and overlap.
        for bad in ["no numbers", "0 1", "0 0 0", "18446744073709551615 2 0",
                    "0 2 18446744073709551615", "0 1 18446744073709551614\n2 1 0",
                    "2 2 0\n1 1 2", "0 3 0\n2 1 3"] {
            std::fs::write(cdir.join("src0.g6map"), format!("g6map-v1 {}\n{bad}\n", src.len())).unwrap();
            assert!(plan_of(&files, &segs, bytes).remap_compact(cdir.to_str().unwrap()).is_err(), "{bad}");
        }
        // a map written for another size of the source is refused
        std::fs::write(cdir.join("src0.g6map"), format!("g6map-v1 {}\n", src.len() + 1)).unwrap();
        assert!(plan_of(&files, &segs, bytes).remap_compact(cdir.to_str().unwrap()).unwrap_err().contains("stale"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn compact_knob_subprocesses() {
        let dir = std::env::temp_dir().join(format!("g6load-env-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for value in [None, Some(""), Some(dir.to_str().unwrap())] {
            // The knob table is cached per process. Test the real boot path in fresh processes, including the
            // usual soft descriptor limit: 300 sources plus their copies need more than 1024 descriptors.
            let mut cmd = std::process::Command::new("sh");
            cmd.args(["-c", "ulimit -Sn 1024; exec \"$@\"", "sh"])
                .arg(std::env::current_exe().unwrap())
                .args(["--exact", "tests::compact_knob_child", "--ignored", "--nocapture"])
                .env_clear();
            if let Some(v) = value { cmd.env("GR8_LOAD_COMPACT", v); }
            assert!(cmd.status().unwrap().success(), "compact knob {value:?}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    #[ignore = "run by compact_knob_subprocesses with a fresh knob table"]
    fn compact_knob_child() {
        let dir = std::env::temp_dir().join(format!("g6load-env-child-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let compact = gr8knobs::LOAD_COMPACT.get();
        let mut files = Vec::new();
        let mut segs = Vec::new();
        for i in 0..300 {
            let name = format!("src{i}");
            let path = dir.join(&name);
            std::fs::write(&path, [0u8; 8]).unwrap();
            files.push(path.to_str().unwrap().to_owned());
            segs.push(Seg { pack_off: i as u64, nbytes: 1, op: Op::Copy, file: i, file_off: 3 });
            if let Some(c) = compact {
                // Deliberately distinguish the copy from the source to prove which descriptor was read.
                std::fs::write(std::path::Path::new(c).join(&name), [42u8]).unwrap();
                std::fs::write(std::path::Path::new(c).join(format!("{name}.g6map")), "g6map-v1 8\n3 1 0\n").unwrap();
            }
        }
        let p = Plan::from_segs(files, segs, Vec::new(), Vec::new(), 300).unwrap();
        let img = Img { bytes: Mutex::new(vec![0xAA; 300]), staging: 4096 };
        let sink = G6lSink { ctx: &img as *const Img as *mut c_void, alloc_staging: alloc, free_staging: free, copy };
        run_cfg(p, 300, &sink, Instant::now(), None, Mode::Read, 1, 4096, None, false).unwrap();
        assert_eq!(img.bytes.into_inner().unwrap(), vec![if compact.is_some() { 42 } else { 0 }; 300]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn plan_load_ranges_skips_unrequested_bytes() {
        let dir = std::env::temp_dir().join(format!("g6load-ranges-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (files, segs, bytes) = fixture(&dir);
        let mut want = vec![0u8; bytes as usize];
        read_range(&plan_of(&files, &segs, bytes), 0, &mut want).unwrap();
        // Request only two non-adjacent segments from the fixture; all other bytes & chunks must stay untouched.
        let kept_ext = [
            G6lExtent { offset: segs[0].0, nbytes: segs[0].1 },
            G6lExtent { offset: segs[segs.len() - 1].0, nbytes: segs[segs.len() - 1].1 },
        ];
        let mut p = plan_of(&files, &segs, bytes);
        p.restrict(&kept_ext).unwrap();
        let img = Img { bytes: Mutex::new(vec![0xCC; bytes as usize]), staging: 65536 };
        let sink = G6lSink { ctx: &img as *const Img as *mut c_void, alloc_staging: alloc, free_staging: free, copy };
        let st = run_cfg(p, bytes, &sink, Instant::now(), None, Mode::Read, 2, 65536, None, true).unwrap();
        let got = img.bytes.into_inner().unwrap();
        let kept_bytes = kept_ext[0].nbytes + kept_ext[1].nbytes;
        assert_eq!(st.read_bytes, kept_bytes, "read {} for kept {}", st.read_bytes, kept_bytes);
        let total_segs: u64 = segs.iter().map(|s| s.1).sum();
        assert!(st.read_bytes < total_segs, "delta range load must read strictly less than full image");
        for e in &kept_ext {
            let a = e.offset as usize;
            let b = (e.offset + e.nbytes) as usize;
            assert_eq!(&got[a..b], &want[a..b], "kept range {a}..{b} mismatch");
        }
        // Empty keep list reads 0 bytes and touches nothing.
        let mut empty_p = plan_of(&files, &segs, bytes);
        empty_p.restrict(&[]).unwrap();
        let img2 = Img { bytes: Mutex::new(vec![0x77; bytes as usize]), staging: 4096 };
        let sink2 = G6lSink { ctx: &img2 as *const Img as *mut c_void, alloc_staging: alloc, free_staging: free, copy };
        let st2 = run_cfg(empty_p, bytes, &sink2, Instant::now(), None, Mode::Read, 2, 4096, None, true).unwrap();
        assert_eq!(st2.read_bytes, 0);
        assert!(img2.bytes.into_inner().unwrap().iter().all(|&x| x == 0x77));
        std::fs::remove_dir_all(&dir).unwrap();
    }

}
