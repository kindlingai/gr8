//! The block stores behind one C handle (g6kvman.h g6kv_tier_*), for the engine to run the pool's copies through:
//!   ssd:PATH          a file of slots on this box (tier::SlotFile, O_DIRECT where the filesystem allows it)
//!   remote:HOST:PORT  a lease on a KV node (remote::RemoteStore, RDMA where both ends can, else TCP)
//!   mem:              this process's memory (tests)
//!   ram:FLOOR+STORE   STORE behind a RAM cache the kernel may take back (ram::RamCache), filled while MemAvailable
//!                     is above FLOOR bytes
//! A block's bytes are rounded up to 4 KiB, the slot an SSD needs, so every store takes the same buffers.

use crate::ram::RamCache;
use crate::remote::{GroupOpts, Opts, RemoteStore};
use crate::tier::{par_for, BlockStore, SlotFile, ALIGN};
use std::cell::RefCell;
use std::ffi::{c_char, c_void, CStr, CString};
use std::io;
use std::sync::RwLock;

pub enum Blocks {
    Ssd(SlotFile),
    Remote(Box<RemoteStore>),
    Mem(RwLock<Vec<u8>>, usize, u64),
    Ram(Box<RamCache>),
}

// GR8_KVMAN_TRANSPORT per box: a rank whose path to the node is routed through another box sets up RDMA but cannot
// write, and auto does not fall back after setup
fn transport() -> io::Result<crate::remote::Want> {
    gr8knobs::KVMAN_TRANSPORT.get().parse().map_err(|e: String| io::Error::new(io::ErrorKind::InvalidInput, e))
}

fn align_slot(block_bytes: usize) -> io::Result<usize> {
    block_bytes
        .checked_add(ALIGN - 1)
        .map(|v| (v / ALIGN) * ALIGN)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "block_bytes overflow"))
}

impl Blocks {
    /// `spec` as above, `name` the lease name on a KV node, `block_bytes` before rounding.
    pub fn open(spec: &str, name: &str, block_bytes: usize, blocks: u64) -> io::Result<Blocks> {
        if let Some(r) = spec.strip_prefix("ram:") {
            let floor = r.split_once('+').and_then(|(f, inner)| Some((f.parse::<u64>().ok()?, inner)));
            let (floor, inner) = floor.ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, format!("store {spec}: ram:FLOOR_BYTES+STORE"))
            })?;
            return Ok(Blocks::Ram(Box::new(RamCache::new(Blocks::open(inner, name, block_bytes, blocks)?, floor)?)));
        }
        let slot = align_slot(block_bytes)?;
        let bad =
            || io::Error::new(io::ErrorKind::InvalidInput, format!("store {spec}: ssd:PATH, remote:HOST:PORT or mem:"));
        let (kind, rest) = spec.split_once(':').ok_or_else(bad)?;
        match kind {
            "ssd" if !rest.is_empty() => {
                let path = std::path::Path::new(rest);
                // tmpfs and some others refuse O_DIRECT: the page cache is then the price of running there
                let f = SlotFile::create(path, slot, blocks, true).or_else(|e| match e.raw_os_error() {
                    Some(22) => SlotFile::create(path, slot, blocks, false),
                    _ => Err(e),
                })?;
                Ok(Blocks::Ssd(f))
            }
            "remote" if !rest.is_empty() => {
                // four ranks share one switch port without PFC: a dropped packet costs one ack timeout, and 4.096 us *
                // 2^17 (0.5 s) leaves room for the retries before a lane fails
                let o = Opts { lanes: THREADS, qp_timeout: 17, want: transport()?, ..Opts::new(name, slot, blocks) };
                Ok(Blocks::Remote(Box::new(RemoteStore::open(&node_addr(rest), &o)?)))
            }
            "mem" => {
                let nblocks = usize::try_from(blocks)
                    .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "mem store block count overflow"))?;
                let total = slot
                    .checked_mul(nblocks)
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "mem store size overflow"))?;
                let mem = if total == 0 {
                    Vec::new()
                } else {
                    let layout = std::alloc::Layout::array::<u8>(total).map_err(|_| {
                        io::Error::new(io::ErrorKind::InvalidInput, "mem store size exceeds max allocation")
                    })?;
                    // SAFETY: total > 0, layout matches Vec<u8>'s global-allocator layout, and alloc_zeroed preserves
                    // demand-zero allocation (calloc) without faulting untouched pages at open.
                    let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
                    if ptr.is_null() {
                        return Err(io::Error::new(io::ErrorKind::OutOfMemory, "mem store allocation failed"));
                    }
                    unsafe { Vec::from_raw_parts(ptr, total, total) }
                };
                Ok(Blocks::Mem(RwLock::new(mem), slot, blocks))
            }
            _ => Err(bad()),
        }
    }

    /// This rank's lease in a group on a KV node (`spec` remote:HOST:PORT only): it starts at the group's floor and
    /// grows and shrinks by whole segments (g6kv_store_*).
    pub fn open_group(spec: &str, name: &str, block_bytes: usize, g: GroupOpts) -> io::Result<Blocks> {
        let slot = align_slot(block_bytes)?;
        let rest = spec.strip_prefix("remote:").filter(|r| !r.is_empty()).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, format!("store {spec}: a group lease is remote:HOST:PORT"))
        })?;
        let o = Opts { lanes: THREADS, qp_timeout: 17, want: transport()?, group: Some(g), ..Opts::new(name, slot, 0) };
        Ok(Blocks::Remote(Box::new(RemoteStore::open(&node_addr(rest), &o)?)))
    }

    fn remote(&self) -> io::Result<&RemoteStore> {
        match self {
            Blocks::Remote(r) => Ok(r),
            Blocks::Ram(c) => c.back.remote(),
            _ => Err(io::Error::new(io::ErrorKind::Unsupported, "not a KV node store")),
        }
    }

    pub fn describe(&self) -> String {
        match self {
            Blocks::Ssd(f) => format!("ssd, {} slots of {} B, O_DIRECT {}", f.slots(), f.slot_bytes(), f.direct()),
            Blocks::Remote(r) => format!(
                "KV node {} from {}, lease {} of {} B, {}{}",
                r.server,
                r.local.ip(),
                r.lease_id,
                r.lease_bytes,
                match r.transport {
                    crate::remote::Transport::Rdma => "RDMA",
                    crate::remote::Transport::Tcp => "TCP",
                },
                r.fallback.as_ref().map_or(String::new(), |f| format!(" (no RDMA: {f})"))
            ),
            Blocks::Mem(_, s, n) => format!("memory, {n} blocks of {s} B"),
            Blocks::Ram(c) => c.describe(),
        }
    }
}

impl BlockStore for Blocks {
    fn block_bytes(&self) -> usize {
        match self {
            Blocks::Ssd(f) => f.slot_bytes(),
            Blocks::Remote(r) => r.block_bytes,
            Blocks::Mem(_, s, _) => *s,
            Blocks::Ram(c) => c.block_bytes(),
        }
    }
    fn blocks(&self) -> u64 {
        match self {
            Blocks::Ssd(f) => f.slots(),
            Blocks::Remote(r) => r.blocks(),
            Blocks::Mem(_, _, n) => *n,
            Blocks::Ram(c) => c.blocks(),
        }
    }
    fn write_block(&self, block: u64, buf: &[u8]) -> io::Result<()> {
        match self {
            Blocks::Ssd(f) => f.write_block(block, buf),
            Blocks::Remote(r) => r.write_block(block, buf),
            Blocks::Ram(c) => c.write_block(block, buf),
            Blocks::Mem(m, s, n) => {
                if block >= *n || buf.len() > *s {
                    return Err(io::Error::new(io::ErrorKind::InvalidInput, "block out of range"));
                }
                let at = block as usize * s;
                m.write().unwrap()[at..at + buf.len()].copy_from_slice(buf);
                Ok(())
            }
        }
    }
    fn read_block(&self, block: u64, buf: &mut [u8]) -> io::Result<()> {
        match self {
            Blocks::Ssd(f) => f.read_block(block, buf),
            Blocks::Remote(r) => r.read_block(block, buf),
            Blocks::Ram(c) => c.read_block(block, buf),
            Blocks::Mem(m, s, n) => {
                if block >= *n || buf.len() > *s {
                    return Err(io::Error::new(io::ErrorKind::InvalidInput, "block out of range"));
                }
                let at = block as usize * s;
                buf.copy_from_slice(&m.read().unwrap()[at..at + buf.len()]);
                Ok(())
            }
        }
    }
}

fn node_addr(rest: &str) -> String {
    if rest.contains(':') {
        rest.to_string()
    } else {
        format!("{rest}:{}", crate::remote::proto::DEFAULT_PORT)
    }
}

/// Blocks a batch call moves at once: an RDMA lane or an O_DIRECT request each.
const THREADS: usize = 8;

thread_local! {
    static LAST: RefCell<CString> = RefCell::new(CString::default());
}

pub(crate) fn fail(e: io::Error) -> i32 {
    LAST.with(|l| *l.borrow_mut() = CString::new(e.to_string().replace('\0', " ")).unwrap_or_default());
    -1
}

/// The message of this thread's last failed g6kv_tier call.
#[no_mangle]
pub extern "C" fn g6kv_tier_error() -> *const c_char {
    LAST.with(|l| l.borrow().as_ptr())
}

/// Opens a store of `blocks` blocks of `block_bytes` (rounded up to 4 KiB) into `*out`. 0, or -1 with
/// g6kv_tier_error.
///
/// # Safety
/// `spec` and `name` must be NUL-terminated strings, `out` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn g6kv_tier_open(
    spec: *const c_char,
    name: *const c_char,
    block_bytes: u64,
    blocks: u64,
    out: *mut *mut Blocks,
) -> i32 {
    if spec.is_null() || name.is_null() || out.is_null() {
        return fail(io::Error::new(io::ErrorKind::InvalidInput, "null argument"));
    }
    let (spec, name) = (CStr::from_ptr(spec).to_string_lossy(), CStr::from_ptr(name).to_string_lossy());
    match Blocks::open(&spec, &name, block_bytes as usize, blocks) {
        Ok(b) => {
            *out = Box::into_raw(Box::new(b));
            0
        }
        Err(e) => fail(e),
    }
}

/// # Safety
/// `t` must come from g6kv_tier_open (or be NULL) and must not be used again.
#[no_mangle]
pub unsafe extern "C" fn g6kv_tier_free(t: *mut Blocks) {
    if !t.is_null() {
        drop(Box::from_raw(t));
    }
}

/// A block's bytes as the store keeps them (rounded up to 4 KiB): every read and write moves this many.
///
/// # Safety
/// `t` must be a live store.
#[no_mangle]
pub unsafe extern "C" fn g6kv_tier_block_bytes(t: *const Blocks) -> u64 {
    (*t).block_bytes() as u64
}

/// Writes the store's description into `buf`, NUL-terminated and cut to `cap`.
///
/// # Safety
/// `t` must be a live store and `buf` hold `cap` bytes.
#[no_mangle]
pub unsafe extern "C" fn g6kv_tier_describe(t: *const Blocks, buf: *mut c_char, cap: usize) {
    if buf.is_null() || cap == 0 {
        return;
    }
    let d = (*t).describe();
    let n = d.len().min(cap - 1);
    std::ptr::copy_nonoverlapping(d.as_ptr() as *const c_char, buf, n);
    *buf.add(n) = 0;
}

/// Writes block `block` from `buf` (g6kv_tier_block_bytes bytes, 4 KiB-aligned for an SSD).
///
/// # Safety
/// `t` must be a live store, `buf` valid for g6kv_tier_block_bytes reads.
#[no_mangle]
pub unsafe extern "C" fn g6kv_tier_write(t: *const Blocks, block: u64, buf: *const c_void) -> i32 {
    let n = (*t).block_bytes();
    match (*t).write_block(block, std::slice::from_raw_parts(buf as *const u8, n)) {
        Ok(()) => 0,
        Err(e) => fail(e),
    }
}

/// Reads block `block` into `buf`.
///
/// # Safety
/// `t` must be a live store, `buf` valid for g6kv_tier_block_bytes writes.
#[no_mangle]
pub unsafe extern "C" fn g6kv_tier_read(t: *const Blocks, block: u64, buf: *mut c_void) -> i32 {
    let n = (*t).block_bytes();
    match (*t).read_block(block, std::slice::from_raw_parts_mut(buf as *mut u8, n)) {
        Ok(()) => 0,
        Err(e) => fail(e),
    }
}

/// Registers the caller's staging memory with a KV node's RDMA device, so blocks inside it skip a copy. A no-op for
/// the other stores.
///
/// # Safety
/// `t` must be a live store, and the memory must outlive it.
#[no_mangle]
pub unsafe extern "C" fn g6kv_tier_register(t: *const Blocks, buf: *mut c_void, len: usize) -> i32 {
    let t = match &*t {
        Blocks::Ram(c) => &c.back,
        t => t,
    };
    match t {
        Blocks::Remote(r) => match r.register(buf as *mut u8, len) {
            Ok(()) => 0,
            Err(e) => fail(e),
        },
        _ => 0,
    }
}

fn ranges_disjoint(addrs: &[usize], len: usize) -> bool {
    if addrs.len() <= 1 || len == 0 {
        return true;
    }
    let mut sorted = addrs.to_vec();
    sorted.sort_unstable();
    if sorted.last().unwrap().checked_add(len).is_none() {
        return false;
    }
    sorted.windows(2).all(|w| w[1] - w[0] >= len)
}

// a batch call: block blocks[i] from or into bufs[i], for i < n
unsafe fn batch(
    t: *const Blocks,
    n: usize,
    blocks: *const u64,
    bufs: *const *mut c_void,
    write: bool,
) -> io::Result<()> {
    if n == 0 {
        return Ok(());
    }
    if blocks.is_null() || bufs.is_null() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "null argument"));
    }
    let (t, len) = (&*t, (*t).block_bytes());
    let blocks = std::slice::from_raw_parts(blocks, n);
    // the workers share the buffers as plain addresses
    let bufs: Vec<usize> = std::slice::from_raw_parts(bufs, n).iter().map(|&p| p as usize).collect();
    if let Blocks::Mem(m, s, cap) = t {
        if blocks.iter().any(|&b| b >= *cap) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "block out of range"));
        }
        let check_offsets = |mem_len: usize| -> io::Result<Vec<usize>> {
            let mut offs = Vec::with_capacity(n);
            for &b in blocks {
                let off = usize::try_from(b)
                    .ok()
                    .and_then(|idx| idx.checked_mul(*s))
                    .and_then(|o| o.checked_add(len).map(|end| (o, end)));
                match off {
                    Some((o, end)) if end <= mem_len => offs.push(o),
                    _ => return Err(io::Error::new(io::ErrorKind::InvalidInput, "block offset out of bounds")),
                }
            }
            Ok(offs)
        };
        if !write {
            let mem = m.read().unwrap();
            let offs = check_offsets(mem.len())?;
            if ranges_disjoint(&bufs, len) {
                let base = mem.as_ptr() as usize;
                return par_for(THREADS.min(n), n, |_, i| {
                    let src = (base + offs[i]) as *const u8;
                    std::ptr::copy_nonoverlapping(src, bufs[i] as *mut u8, len);
                    Ok(())
                });
            }
            for i in 0..n {
                let at = offs[i];
                std::slice::from_raw_parts_mut(bufs[i] as *mut u8, len).copy_from_slice(&mem[at..at + len]);
            }
            return Ok(());
        }
        let mut mem = m.write().unwrap();
        let offs = check_offsets(mem.len())?;
        let distinct = (0..n).all(|i| !blocks[i + 1..].contains(&blocks[i]));
        if distinct {
            let base = mem.as_mut_ptr() as usize;
            return par_for(THREADS.min(n), n, |_, i| {
                let dst = (base + offs[i]) as *mut u8;
                std::ptr::copy_nonoverlapping(bufs[i] as *const u8, dst, len);
                Ok(())
            });
        }
        for i in 0..n {
            let at = offs[i];
            mem[at..at + len].copy_from_slice(std::slice::from_raw_parts(bufs[i] as *const u8, len));
        }
        return Ok(());
    }
    par_for(THREADS.min(n), n, |_, i| {
        if write {
            t.write_block(blocks[i], std::slice::from_raw_parts(bufs[i] as *const u8, len))
        } else {
            t.read_block(blocks[i], std::slice::from_raw_parts_mut(bufs[i] as *mut u8, len))
        }
    })
}

/// Writes `n` blocks at once, block `blocks[i]` from `bufs[i]`, on up to 8 threads.
/// On `mem:` stores, duplicate destination block IDs fall back to sequential order (last entry wins).
///
/// # Safety
/// `t` must be a live store; `blocks` and `bufs` hold `n` entries, each buffer valid for g6kv_tier_block_bytes reads.
#[no_mangle]
pub unsafe extern "C" fn g6kv_tier_write_many(
    t: *const Blocks,
    n: usize,
    blocks: *const u64,
    bufs: *const *mut c_void,
) -> i32 {
    match batch(t, n, blocks, bufs, true) {
        Ok(()) => 0,
        Err(e) => fail(e),
    }
}

/// Reads `n` blocks at once, block `blocks[i]` into `bufs[i]`, on up to 8 threads.
/// On `mem:` stores, mutually disjoint destination ranges copy in parallel (even for repeated source block IDs);
/// overlapping destination byte ranges fall back to sequential order (last entry wins).
///
/// # Safety
/// As g6kv_tier_write_many, each buffer valid for g6kv_tier_block_bytes writes.
#[no_mangle]
pub unsafe extern "C" fn g6kv_tier_read_many(
    t: *const Blocks,
    n: usize,
    blocks: *const u64,
    bufs: *const *mut c_void,
) -> i32 {
    match batch(t, n, blocks, bufs, false) {
        Ok(()) => 0,
        Err(e) => fail(e),
    }
}

/// Opens this rank's lease in group `group` on a KV node into `*out` (spec remote:HOST:PORT): `nr` ranks, this one
/// `rank`, never below floor_bytes nor past cap_bytes, weight 1000 = 1x (0 = 1000). Every rank of a cluster gives the
/// same group, ranks, sizes and weight. 0, or -1 with g6kv_tier_error.
///
/// # Safety
/// `spec`, `name` and `group` must be NUL-terminated strings, `out` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn g6kv_tier_open_group(
    spec: *const c_char,
    name: *const c_char,
    group: *const c_char,
    nr: u32,
    rank: u32,
    floor_bytes: u64,
    cap_bytes: u64,
    weight: u32,
    block_bytes: u64,
    out: *mut *mut Blocks,
) -> i32 {
    if spec.is_null() || name.is_null() || group.is_null() || out.is_null() {
        return fail(io::Error::new(io::ErrorKind::InvalidInput, "null argument"));
    }
    let s = |p: *const c_char| CStr::from_ptr(p).to_string_lossy().into_owned();
    let g = GroupOpts { group: s(group), nr, rank, floor_bytes, cap_bytes, weight };
    match Blocks::open_group(&s(spec), &s(name), block_bytes as usize, g) {
        Ok(b) => {
            *out = Box::into_raw(Box::new(b));
            0
        }
        Err(e) => fail(e),
    }
}

/// Blocks in the store now.
///
/// # Safety
/// `t` must be a live store.
#[no_mangle]
pub unsafe extern "C" fn g6kv_store_blocks(t: *const Blocks) -> u64 {
    (*t).blocks()
}

/// Blocks a segment of a group lease, or 0 for a store that does not grow or shrink.
///
/// # Safety
/// `t` must be a live store.
#[no_mangle]
pub unsafe extern "C" fn g6kv_store_seg_blocks(t: *const Blocks) -> u64 {
    (*t).remote().map_or(0, |r| r.per_seg)
}

/// Segments in a group lease now (0 for any other store).
///
/// # Safety
/// `t` must be a live store.
#[no_mangle]
pub unsafe extern "C" fn g6kv_store_segs(t: *const Blocks) -> u64 {
    (*t).remote().map_or(0, |r| if r.per_seg == 0 { 0 } else { r.segs() })
}

/// g6kv_store_report's answer, in segments per rank: grow every rank by `grant`, or shrink every rank by `give`.
#[repr(C)]
pub struct G6kvReport {
    pub grant: u64,
    pub give: u64,
    pub unclaimed: u64,
    pub txn: u64,
}

/// The head's report to the node (rank 0 only): `want` segments more per rank (0 = none), and `n` ages in ms of its
/// coldest blocks (g6kv_tier_coldest). The node's answer goes into `*out`. 0, or -1 with g6kv_tier_error.
///
/// # Safety
/// `t` must be a live store, `ages` hold `n` values (or be NULL when n = 0), `out` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn g6kv_store_report(
    t: *const Blocks,
    want: u64,
    ages: *const u64,
    n: usize,
    out: *mut G6kvReport,
) -> i32 {
    if out.is_null() || (n > 0 && ages.is_null()) {
        return fail(io::Error::new(io::ErrorKind::InvalidInput, "null argument"));
    }
    let ages = if n == 0 { &[][..] } else { std::slice::from_raw_parts(ages, n) };
    match (*t).remote().and_then(|r| r.report(want, ages)) {
        Ok(x) => {
            *out = G6kvReport { grant: x.grant, give: x.give, unclaimed: x.unclaimed, txn: x.txn };
            0
        }
        Err(e) => fail(e),
    }
}

/// The node refused a GROW or SHRINK (a transaction it no longer has open, or no room): the store keeps its size.
/// Every rank gets the same answer, so the cluster stays in lock step.
pub const STORE_REFUSED: i32 = 1;

fn refused(e: &io::Error) -> bool {
    matches!(e.kind(), io::ErrorKind::StaleNetworkFileHandle | io::ErrorKind::OutOfMemory)
}

/// Grows a group lease to `segs` segments under transaction `txn` (g6kv_store_report's); the store's blocks after it
/// in `*blocks`. Then g6kv_tier_resize the tier to them. 0, 1 (STORE_REFUSED, with g6kv_tier_error) or -1.
///
/// # Safety
/// `t` must be a live store and `blocks` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn g6kv_store_grow(t: *const Blocks, segs: u64, txn: u64, blocks: *mut u64) -> i32 {
    match (*t).remote().and_then(|r| r.grow(segs, txn)) {
        Ok(b) => {
            if !blocks.is_null() {
                *blocks = b;
            }
            0
        }
        Err(e) => {
            let r = refused(&e);
            let c = fail(e);
            if r {
                STORE_REFUSED
            } else {
                c
            }
        }
    }
}

/// Shrinks a group lease to its first `segs` segments under the give `txn`; the blocks after it in `*blocks`. Only
/// after the tier was resized below them (g6kv_tier_resize) and its copies ran: nothing may touch the blocks past them.
/// 0, 1 (STORE_REFUSED, with g6kv_tier_error) or -1.
///
/// # Safety
/// `t` must be a live store and `blocks` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn g6kv_store_shrink(t: *const Blocks, segs: u64, txn: u64, blocks: *mut u64) -> i32 {
    match (*t).remote().and_then(|r| r.shrink(segs, txn)) {
        Ok(b) => {
            if !blocks.is_null() {
                *blocks = b;
            }
            0
        }
        Err(e) => {
            let r = refused(&e);
            let c = fail(e);
            if r {
                STORE_REFUSED
            } else {
                c
            }
        }
    }
}

/// A RAM cache's counters (ram:FLOOR+STORE): reads served from RAM, reads that went to the store, and writes not
/// cached for lack of free memory. 0, or -1 for a store without one.
///
/// # Safety
/// `t` must be a live store and `out` valid for three writes.
#[no_mangle]
pub unsafe extern "C" fn g6kv_tier_ram_stats(t: *const Blocks, out: *mut u64) -> i32 {
    match &*t {
        Blocks::Ram(c) if !out.is_null() => {
            use std::sync::atomic::Ordering::Relaxed;
            *out = c.hits.load(Relaxed);
            *out.add(1) = c.misses.load(Relaxed);
            *out.add(2) = c.skipped.load(Relaxed);
            0
        }
        _ => -1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mem_open_rejects_size_overflow() {
        assert_eq!(
            Blocks::open("mem:", "t", usize::MAX, 1).err().map(|e| e.kind()),
            Some(io::ErrorKind::InvalidInput)
        );
        assert_eq!(
            Blocks::open("mem:", "t", ALIGN, u64::MAX).err().map(|e| e.kind()),
            Some(io::ErrorKind::InvalidInput)
        );
        let over_blocks = (usize::MAX / ALIGN) as u64 + 1;
        assert_eq!(
            Blocks::open("mem:", "t", ALIGN, over_blocks).err().map(|e| e.kind()),
            Some(io::ErrorKind::InvalidInput)
        );
        // Product fits usize but exceeds Vec<u8>'s max legal allocation (isize::MAX): must fail without allocating/panicking.
        let over_isize_blocks = ((isize::MAX as usize) / ALIGN + 1) as u64;
        let total = ALIGN.checked_mul(over_isize_blocks as usize).unwrap();
        assert!(total > isize::MAX as usize);
        assert_eq!(
            Blocks::open("mem:", "t", ALIGN, over_isize_blocks).err().map(|e| e.kind()),
            Some(io::ErrorKind::InvalidInput)
        );
        let spec = CString::new("mem:").unwrap();
        let name = CString::new("t").unwrap();
        let mut out: *mut Blocks = std::ptr::null_mut();
        unsafe {
            assert_eq!(g6kv_tier_open(spec.as_ptr(), name.as_ptr(), ALIGN as u64, over_isize_blocks, &mut out), -1);
            assert!(out.is_null());
        }
        // Zero-block mem store succeeds cleanly without calling alloc_zeroed(0)
        let empty = Blocks::open("mem:", "t", ALIGN, 0).unwrap();
        assert_eq!(empty.blocks(), 0);
        assert_eq!(empty.block_bytes(), ALIGN);
    }

    #[test]
    fn mem_batch_read_ranges_disjoint_check() {
        assert!(ranges_disjoint(&[], 4096));
        assert!(ranges_disjoint(&[100], 4096));
        assert!(ranges_disjoint(&[100, 100], 0));
        // Adjacent non-overlapping ranges in either order
        assert!(ranges_disjoint(&[0, 4096, 8192], 4096));
        assert!(ranges_disjoint(&[8192, 0, 4096], 4096));
        // Identical or partially overlapping destinations
        assert!(!ranges_disjoint(&[4096, 4096], 4096));
        assert!(!ranges_disjoint(&[4096, 4096 + 64], 4096));
        assert!(!ranges_disjoint(&[8192, 4096 + 4095, 0], 4096));
        // Address arithmetic overflow must fall back to serial
        assert!(!ranges_disjoint(&[0, usize::MAX - 16], 4096));
    }

    #[test]
    fn mem_batch_parallel_and_duplicate_roundtrip() {
        let store = Blocks::open("mem:", "t", 5000, 8).unwrap();
        let slot = store.block_bytes();
        assert_eq!(slot, 8192);
        let mut w0 = vec![0x11u8; slot];
        let mut w1 = vec![0x22u8; slot];
        let mut w2 = vec![0x33u8; slot];
        let ids = [5u64, 1u64, 7u64];
        let mut wptrs = [w0.as_mut_ptr() as *mut c_void, w1.as_mut_ptr() as *mut c_void, w2.as_mut_ptr() as *mut c_void];
        unsafe {
            assert_eq!(g6kv_tier_write_many(&store, ids.len(), ids.as_ptr(), wptrs.as_mut_ptr()), 0);
            let mut r0 = vec![0u8; slot];
            let mut r1 = vec![0u8; slot];
            let mut r2 = vec![0u8; slot];
            let mut rptrs = [r0.as_mut_ptr() as *mut c_void, r1.as_mut_ptr() as *mut c_void, r2.as_mut_ptr() as *mut c_void];
            assert_eq!(g6kv_tier_read_many(&store, ids.len(), ids.as_ptr(), rptrs.as_mut_ptr()), 0);
            assert_eq!(r0, w0);
            assert_eq!(r1, w1);
            assert_eq!(r2, w2);
            // Repeated source block IDs into separate disjoint output buffers stay on the parallel path
            let rep_ids = [5u64, 5u64, 5u64];
            let mut rr0 = vec![0u8; slot];
            let mut rr1 = vec![0u8; slot];
            let mut rr2 = vec![0u8; slot];
            let mut rrptrs =
                [rr0.as_mut_ptr() as *mut c_void, rr1.as_mut_ptr() as *mut c_void, rr2.as_mut_ptr() as *mut c_void];
            assert_eq!(g6kv_tier_read_many(&store, rep_ids.len(), rep_ids.as_ptr(), rrptrs.as_mut_ptr()), 0);
            assert_eq!(rr0, w0);
            assert_eq!(rr1, w0);
            assert_eq!(rr2, w0);
            // Identical read destinations fall back to sequential order (last entry wins)
            let mut r_same = vec![0u8; slot];
            let same_ids = [5u64, 7u64];
            let mut same_ptrs = [r_same.as_mut_ptr() as *mut c_void, r_same.as_mut_ptr() as *mut c_void];
            assert_eq!(g6kv_tier_read_many(&store, same_ids.len(), same_ids.as_ptr(), same_ptrs.as_mut_ptr()), 0);
            assert_eq!(r_same, w2);
            // Partially overlapping read destinations fall back to sequential order without racing
            let mut r_ov = vec![0u8; slot + 64];
            let ov_ids = [5u64, 7u64];
            let mut ov_ptrs = [r_ov.as_mut_ptr() as *mut c_void, r_ov.as_mut_ptr().add(64) as *mut c_void];
            assert_eq!(g6kv_tier_read_many(&store, ov_ids.len(), ov_ids.as_ptr(), ov_ptrs.as_mut_ptr()), 0);
            assert!(r_ov[..64].iter().all(|&b| b == 0x11));
            assert!(r_ov[64..].iter().all(|&b| b == 0x33));
            // Duplicate target block writes sequentially (last writer wins)
            let dup_ids = [1u64, 1u64];
            let mut dup_ptrs = [w0.as_mut_ptr() as *mut c_void, w2.as_mut_ptr() as *mut c_void];
            assert_eq!(g6kv_tier_write_many(&store, dup_ids.len(), dup_ids.as_ptr(), dup_ptrs.as_mut_ptr()), 0);
            let mut rdup = vec![0u8; slot];
            let mut rdup_ptr = [rdup.as_mut_ptr() as *mut c_void];
            assert_eq!(g6kv_tier_read_many(&store, 1, &1u64, rdup_ptr.as_mut_ptr()), 0);
            assert_eq!(rdup, w2);
        }
    }
}
