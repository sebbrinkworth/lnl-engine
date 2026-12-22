//! Persistent worker pool tuned for Lunar Lake's 4 P + 4 E cores.
//!
//! * The caller is worker 0; a region is published as one packed atomic word.
//! * Workers claim entry with a CAS while the region is open. The caller closes
//!   the gate once tasks are exhausted and waits only for workers that actually
//!   entered, so a preempted worker never stalls a region.
//! * [`DecodeSpinGuard`] keeps workers hot across the many short regions of one
//!   forward pass. With no guard alive, idle workers spin briefly and then park
//!   with no timeout: an idle engine uses zero CPU.

use std::any::Any;
use std::cell::Cell;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

use npu4_core::env::{env_flag, env_parse};

/// Packed worker-pool generation state (u64):
///   bits  0..31: generation tag
///   bit      32: closed flag (no new worker may enter this region)
///   bits 33..47: active/entered worker count (CAS-claimed)
///   bits 48..63: participating worker width (`used`)
const POOL_GEN_MASK: u64 = 0xffff_ffff;
const POOL_CLOSED_BIT: u64 = 1u64 << 32;
const POOL_ACTIVE_SHIFT: u32 = 33;
const POOL_ACTIVE_UNIT: u64 = 1u64 << POOL_ACTIVE_SHIFT;
const POOL_ACTIVE_MASK: u64 = ((1u64 << 15) - 1) << POOL_ACTIVE_SHIFT;
const POOL_USED_SHIFT: u32 = 48;

/// `spin_loop` iterations an idle worker burns before parking.
const IDLE_SPINS: usize = 20_000;

/// CPUs within this percentage of the top `cpu_capacity` count as P-cores.
const PCORE_CAPACITY_PCT: u32 = 90;

type JobFn = unsafe fn(*const (), usize);

#[inline]
unsafe fn job_trampoline<F: Fn(usize) + Sync>(ctx: *const (), wid: usize) {
    let f = &*(ctx as *const F);
    f(wid);
}

struct SharedPool {
    n: usize,
    /// Packed generation / closed / active-count / used-width state.
    state: AtomicU64,
    func: AtomicPtr<()>,
    ctx: AtomicPtr<()>,
    threads: Mutex<Vec<Option<std::thread::Thread>>>,
    /// Live [`DecodeSpinGuard`]s. Workers spin instead of parking while > 0.
    spin_depth: AtomicUsize,
    /// Serializes regions from concurrent callers.
    region: Mutex<()>,
    /// First panic payload raised by a worker in the current region.
    panic: Mutex<Option<Box<dyn Any + Send>>>,
    pworkers: Vec<usize>,
    eworkers: Vec<usize>,
}

static POOL: OnceLock<&'static SharedPool> = OnceLock::new();

thread_local! {
    /// Set while this thread executes a region, so nested calls run inline
    /// instead of deadlocking on the region lock.
    static IN_REGION: Cell<bool> = const { Cell::new(false) };
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Logical CPUs this process may run on.
fn allowed_cpus() -> Vec<usize> {
    let mut allowed = Vec::new();
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) == 0 {
            allowed.extend((0..libc::CPU_SETSIZE as usize).filter(|&c| libc::CPU_ISSET(c, &set)));
        }
    }
    if allowed.is_empty() {
        allowed.extend(0..std::thread::available_parallelism().map_or(1, |v| v.get()));
    }
    allowed
}

fn cpu_capacity(cpu: usize) -> Option<u32> {
    std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/cpu_capacity"))
        .ok()
        .and_then(|s| s.trim().parse().ok())
}

/// P-core flag per capacity. CPUs without a reported capacity, and every CPU
/// of a homogeneous set, count as P-cores.
fn pcore_flags(caps: &[Option<u32>]) -> Vec<bool> {
    let max = caps.iter().flatten().copied().max().unwrap_or(0);
    caps.iter()
        .map(|c| c.map_or(true, |v| v.saturating_mul(100) >= max.saturating_mul(PCORE_CAPACITY_PCT)))
        .collect()
}

fn pin_thread_to_cpu(cpu: usize) {
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_SET(cpu, &mut set);
        let _ = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}

/// One CPU per worker, honouring `LNL_PIN_PCORES` and `LNL_THREADS`.
fn worker_cpus() -> Vec<usize> {
    let mut base = allowed_cpus();
    if env_flag("LNL_PIN_PCORES", false) {
        let caps: Vec<_> = base.iter().map(|&c| cpu_capacity(c)).collect();
        let mut keep = pcore_flags(&caps).into_iter();
        base.retain(|_| keep.next().unwrap_or(true));
    }
    let n = env_parse::<usize>("LNL_THREADS")
        .filter(|&v| v > 0)
        .unwrap_or(base.len())
        .clamp(1, 64);
    (0..n).map(|i| base[i % base.len()]).collect()
}

fn pool() -> &'static SharedPool {
    POOL.get_or_init(|| {
        let cpus = worker_cpus();
        let caps: Vec<_> = cpus.iter().map(|&c| cpu_capacity(c)).collect();
        let is_p = pcore_flags(&caps);
        let n = cpus.len();
        let sp: &'static SharedPool = Box::leak(Box::new(SharedPool {
            n,
            state: AtomicU64::new(0),
            func: AtomicPtr::new(std::ptr::null_mut()),
            ctx: AtomicPtr::new(std::ptr::null_mut()),
            threads: Mutex::new((0..n).map(|_| None).collect()),
            spin_depth: AtomicUsize::new(0),
            region: Mutex::new(()),
            panic: Mutex::new(None),
            pworkers: (0..n).filter(|&w| is_p[w]).collect(),
            eworkers: (0..n).filter(|&w| !is_p[w]).collect(),
        }));
        // Pin the calling thread as worker 0 too (opt-out for A/B).
        if env_flag("LNL_PIN_MAIN", true) {
            pin_thread_to_cpu(cpus[0]);
        }
        for (wid, &cpu) in cpus.iter().enumerate().skip(1) {
            std::thread::Builder::new()
                .name(format!("lnl-cpu-{wid}"))
                .stack_size(1024 * 1024)
                .spawn(move || {
                    pin_thread_to_cpu(cpu);
                    IN_REGION.set(true);
                    lock(&sp.threads)[wid] = Some(std::thread::current());
                    worker_loop(sp, wid);
                })
                .expect("spawn cpu worker");
        }
        sp
    })
}

fn worker_loop(sp: &'static SharedPool, wid: usize) -> ! {
    let mut last = 0u64;
    let mut idle = 0usize;
    loop {
        let w = sp.state.load(Ordering::Acquire);
        let gen = w & POOL_GEN_MASK;
        if gen == last {
            if sp.spin_depth.load(Ordering::Relaxed) > 0 {
                idle = 0;
                std::hint::spin_loop();
            } else if idle < IDLE_SPINS {
                idle += 1;
                std::hint::spin_loop();
            } else {
                // `idle` stays saturated: after a spurious wake with no new
                // region the worker parks again instead of re-spinning.
                std::thread::park();
            }
            continue;
        }
        idle = 0;
        let used = (w >> POOL_USED_SHIFT) as usize;
        if wid >= used || w & POOL_CLOSED_BIT != 0 {
            last = gen;
            continue;
        }
        // Claim entry only while this generation is still open. On failure the
        // state moved (another claim, or the close): re-evaluate from scratch.
        if sp
            .state
            .compare_exchange_weak(w, w + POOL_ACTIVE_UNIT, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            continue;
        }
        last = gen;
        // The successful claim pins the caller's stack closure: the caller
        // cannot leave the region before this worker's release below.
        let f = sp.func.load(Ordering::Relaxed);
        let c = sp.ctx.load(Ordering::Relaxed);
        let run = AssertUnwindSafe(|| unsafe {
            let func: JobFn = std::mem::transmute(f);
            func(c, wid)
        });
        if let Err(payload) = catch_unwind(run) {
            lock(&sp.panic).get_or_insert(payload);
        }
        sp.state.fetch_sub(POOL_ACTIVE_UNIT, Ordering::Release);
    }
}

pub fn num_cpu_threads() -> usize {
    pool().n
}

/// Keeps pool workers hot for the scope of a forward pass or draft round.
/// Guards nest and may live on several threads; workers park once the last one
/// is dropped.
#[must_use = "workers stop spinning as soon as the guard is dropped"]
pub struct DecodeSpinGuard(());

pub fn enter_decode_spin() -> DecodeSpinGuard {
    let sp = pool();
    if sp.spin_depth.fetch_add(1, Ordering::AcqRel) == 0 {
        // Regions skip the wake-up while spinning, so wake everyone here.
        unpark(sp, sp.n);
    }
    DecodeSpinGuard(())
}

impl Drop for DecodeSpinGuard {
    fn drop(&mut self) {
        pool().spin_depth.fetch_sub(1, Ordering::AcqRel);
    }
}

fn unpark(sp: &SharedPool, used: usize) {
    for t in lock(&sp.threads)[1..used].iter().flatten() {
        t.unpark();
    }
}

/// Closes the region and waits for every entered worker, also when the
/// caller's own share of the work unwinds.
struct CloseRegion<'a>(&'a SharedPool);

impl Drop for CloseRegion<'_> {
    fn drop(&mut self) {
        self.0.state.fetch_or(POOL_CLOSED_BIT, Ordering::AcqRel);
        while self.0.state.load(Ordering::Acquire) & POOL_ACTIVE_MASK != 0 {
            std::hint::spin_loop();
        }
        IN_REGION.set(false);
        if std::thread::panicking() {
            // The caller's own panic wins; do not leak a worker's into the
            // next region.
            lock(&self.0.panic).take();
        }
    }
}

/// Run `f(worker_id)` on the caller and up to `used - 1` pool workers. A worker
/// may miss the region entirely, so `f` must pull its work from shared state.
fn run_workers<F>(sp: &'static SharedPool, used: usize, f: F)
where
    F: Fn(usize) + Sync,
{
    let _region = lock(&sp.region);
    sp.func.store(job_trampoline::<F> as *mut (), Ordering::Relaxed);
    sp.ctx.store(&f as *const F as *mut (), Ordering::Relaxed);
    let gen = (sp.state.load(Ordering::Relaxed) as u32).wrapping_add(1).max(1);
    let word = gen as u64 | (used as u64) << POOL_USED_SHIFT;
    IN_REGION.set(true);
    sp.state.store(word, Ordering::Release);
    let close = CloseRegion(sp);
    if sp.spin_depth.load(Ordering::Relaxed) == 0 {
        unpark(sp, used);
    }
    f(0);
    drop(close);
    let payload = lock(&sp.panic).take();
    if let Some(p) = payload {
        resume_unwind(p);
    }
}

/// Run `f(task)` once for every `task in 0..ntasks` on up to
/// [`num_cpu_threads`] workers. Nested calls run inline on the calling worker.
pub fn parallel_for<F>(ntasks: usize, f: F)
where
    F: Fn(usize) + Sync,
{
    if ntasks <= 1 || IN_REGION.get() || pool().n <= 1 {
        (0..ntasks).for_each(f);
        return;
    }
    let sp = pool();
    let next = AtomicUsize::new(0);
    run_workers(sp, sp.n.min(ntasks), |_wid| loop {
        let t = next.fetch_add(1, Ordering::Relaxed);
        if t >= ntasks {
            break;
        }
        f(t);
    });
}

/// Asymmetric P/E scheduling: `f(true, t)` for `n_big` heavy tasks on P-core
/// workers and `f(false, t)` for `n_small` light tasks on E-core workers.
///
/// Attention over 16-row trees uses a 10-row / 6-row split, close to the ~1.6x
/// core-speed ratio, so all eight cores finish together. Homogeneous CPUs and
/// single-worker pools fall back to dynamic scheduling.
pub fn parallel_for_split<F>(n_big: usize, n_small: usize, f: F)
where
    F: Fn(bool, usize) + Sync,
{
    let total = n_big + n_small;
    let run = |t: usize| {
        if t < n_big {
            f(true, t)
        } else {
            f(false, t - n_big)
        }
    };
    if total <= 1 || IN_REGION.get() || pool().n <= 1 {
        (0..total).for_each(run);
        return;
    }
    let sp = pool();
    if sp.pworkers.is_empty() || sp.eworkers.is_empty() || n_big == 0 || n_small == 0 || total > 64 {
        parallel_for(total, run);
        return;
    }
    // Static striding per role. A worker that misses the entry gate leaves its
    // stripe undone; the caller completes those tasks after the join.
    let done = AtomicU64::new(0);
    run_workers(sp, sp.n, |wid| {
        let (role, base, count) = match sp.pworkers.iter().position(|&w| w == wid) {
            Some(_) => (&sp.pworkers, 0, n_big),
            None => (&sp.eworkers, n_big, n_small),
        };
        let rank = role.iter().position(|&w| w == wid).unwrap_or(0);
        for t in (rank..count).step_by(role.len()) {
            run(base + t);
            done.fetch_or(1u64 << (base + t), Ordering::Release);
        }
    });
    let done = done.into_inner();
    (0..total).filter(|t| done >> t & 1 == 0).for_each(run);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    /// The pool is process-global, so tests that observe its idle state must
    /// not overlap tests that hold spin guards.
    static SERIAL: Mutex<()> = Mutex::new(());

    fn hit_counters(n: usize) -> Vec<AtomicUsize> {
        (0..n).map(|_| AtomicUsize::new(0)).collect()
    }

    #[test]
    fn parallel_for_runs_every_task() {
        let out = hit_counters(64);
        parallel_for(64, |i| out[i].store(i * 2 + 1, Ordering::Relaxed));
        for (i, v) in out.iter().enumerate() {
            assert_eq!(v.load(Ordering::Relaxed), i * 2 + 1);
        }
    }

    #[test]
    fn worker_pool_packed_gen_used_varied_widths() {
        let n = num_cpu_threads();
        assert!(n >= 1);
        for round in 0..120usize {
            let hits = hit_counters(1 + ((round * 7 + 3) % (n + 4)));
            parallel_for(hits.len(), |t| {
                hits[t].fetch_add(1, Ordering::Relaxed);
            });
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
            if n > 1 {
                let sp = pool();
                let _region = lock(&sp.region);
                let w = sp.state.load(Ordering::Relaxed);
                if w & POOL_GEN_MASK == 0 {
                    continue; // no region has been published yet
                }
                let used = (w >> POOL_USED_SHIFT) as usize;
                assert!(used >= 1 && used <= n);
                assert_eq!(w & POOL_ACTIVE_MASK, 0);
                assert_ne!(w & POOL_CLOSED_BIT, 0);
            }
        }
    }

    #[test]
    fn worker_pool_multithreaded_stress() {
        // Several producers hammer the shared pool with varied task widths;
        // every task must execute exactly once and stack-local closures must
        // never be touched after their call returns.
        std::thread::scope(|scope| {
            for tid in 0..4usize {
                scope.spawn(move || {
                    for round in 0..160usize {
                        let ntasks = 1 + ((tid * 131 + round * 17) % 37);
                        let hits = hit_counters(ntasks);
                        parallel_for(ntasks, |t| {
                            hits[t].fetch_add(1, Ordering::Relaxed);
                        });
                        assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
                        let tag = ((tid as u64) << 32 | round as u64).wrapping_mul(0x9e37_79b9);
                        let local: Vec<AtomicU64> = (0..ntasks).map(|_| AtomicU64::new(0)).collect();
                        parallel_for(ntasks, |t| local[t].store(tag ^ t as u64, Ordering::Relaxed));
                        for (t, v) in local.iter().enumerate() {
                            assert_eq!(v.load(Ordering::Relaxed), tag ^ t as u64);
                        }
                    }
                });
            }
        });
    }

    #[test]
    fn split_runs_each_role_task_exactly_once() {
        for round in 0..200usize {
            let (nb, ns) = (1 + round % 9, round % 7);
            let hits = hit_counters(nb + ns);
            parallel_for_split(nb, ns, |big, t| {
                assert!(t < if big { nb } else { ns });
                hits[if big { t } else { nb + t }].fetch_add(1, Ordering::Relaxed);
            });
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1), "round {round}");
        }
    }

    #[test]
    fn nested_regions_run_inline() {
        let hits = hit_counters(8 * 5);
        parallel_for(8, |a| {
            parallel_for(5, |b| {
                hits[a * 5 + b].fetch_add(1, Ordering::Relaxed);
            })
        });
        assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
    }

    #[test]
    fn panicking_task_propagates_and_pool_survives() {
        for bad in [0usize, 13, 31] {
            let r = catch_unwind(AssertUnwindSafe(|| {
                parallel_for(32, |t| {
                    if t == bad {
                        // `resume_unwind` skips the panic hook: quiet test log.
                        resume_unwind(Box::new("task failed"));
                    }
                });
            }));
            assert!(r.is_err());
            let hits = hit_counters(32);
            parallel_for(32, |t| {
                hits[t].fetch_add(1, Ordering::Relaxed);
            });
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
        }
    }

    #[test]
    fn pcore_classification() {
        // Lunar Lake: 4 P-cores (1024) and 4 E-cores.
        let caps: Vec<_> = [1024, 1024, 1010, 1024, 620, 620, 620, 620].map(Some).to_vec();
        assert_eq!(pcore_flags(&caps), [true, true, true, true, false, false, false, false]);
        assert_eq!(pcore_flags(&[Some(620); 3]), [true; 3]);
        assert_eq!(pcore_flags(&[None, None]), [true; 2]);
    }

    #[test]
    fn decode_spin_guard_is_refcounted() {
        let _serial = lock(&SERIAL);
        let depth = || pool().spin_depth.load(Ordering::Acquire);
        assert_eq!(depth(), 0);
        let outer = enter_decode_spin();
        {
            let _inner = enter_decode_spin();
            assert_eq!(depth(), 2);
        }
        // Dropping a nested guard must not park workers under the outer one.
        assert_eq!(depth(), 1);
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    for _ in 0..500 {
                        let _g = enter_decode_spin();
                        assert!(depth() >= 2);
                    }
                });
            }
        });
        assert_eq!(depth(), 1);
        drop(outer);
        assert_eq!(depth(), 0);
        // A panicking forward pass must release its guard too.
        let r = catch_unwind(|| {
            let _g = enter_decode_spin();
            resume_unwind(Box::new(()));
        });
        assert!(r.is_err());
        assert_eq!(depth(), 0);
    }

    /// CPU time (clock ticks) consumed by all pool worker threads.
    fn worker_ticks() -> u64 {
        let mut total = 0;
        for ent in std::fs::read_dir("/proc/self/task").unwrap().flatten() {
            let Ok(stat) = std::fs::read_to_string(ent.path().join("stat")) else { continue };
            let Some((head, tail)) = stat.rsplit_once(')') else { continue };
            if !head.contains("(lnl-cpu-") {
                continue;
            }
            let f: Vec<&str> = tail.split_whitespace().collect();
            total += f[11].parse::<u64>().unwrap() + f[12].parse::<u64>().unwrap();
        }
        total
    }

    /// Needs a quiet pool, so it only measures reliably when run on its own:
    /// `cargo test --release -p npu4-cpu -- --ignored --test-threads=1`.
    #[test]
    #[ignore = "timing-sensitive; run alone"]
    fn idle_workers_use_no_cpu() {
        let _serial = lock(&SERIAL);
        parallel_for(64, |_| {});
        drop(enter_decode_spin());
        std::thread::sleep(Duration::from_millis(100));
        let (t0, before) = (Instant::now(), worker_ticks());
        std::thread::sleep(Duration::from_millis(1000));
        let used = worker_ticks() - before;
        assert_eq!(used, 0, "{used} ticks over {:?}", t0.elapsed());
    }
}
