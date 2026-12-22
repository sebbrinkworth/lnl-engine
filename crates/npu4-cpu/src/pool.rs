//! Persistent worker pool tuned for Lunar Lake's 4 P + 4 E cores.
//!
//! * The caller is worker 0. A region is published as one word that holds its
//!   number and the tasks nobody has claimed yet.
//! * A worker claims one task at a time with a CAS on that word, so it can only
//!   take work of the region it has seen, and the caller waits for claimed tasks
//!   only: a worker that is descheduled between tasks delays nobody, and what it
//!   would have done, others do. One that loses its core within a task still
//!   holds up the region; short tasks keep that rare.
//! * [`DecodeSpinGuard`] keeps workers awake across the many short regions of
//!   one forward pass, dozing with `umwait` where the CPU has it. With no guard
//!   alive, idle workers wait briefly and then park with no timeout: an idle
//!   engine uses zero CPU.

use std::any::Any;
use std::cell::Cell;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use npu4_core::env::{env_flag, env_parse};
use npu4_core::idle;

/// The state word: region number in the upper half, then the unclaimed heavy
/// and light tasks.
const REGION: u32 = 32;
const HEAVY: u64 = 1 << 16;
const LIGHT: u64 = 1;
const COUNT: u64 = 0xffff;
const MAX_TASKS: usize = COUNT as usize;

/// `pause`s before a thread dozes: most waits within a region are shorter.
const PAUSES: usize = 200;
/// How long an idle worker stays awake without a guard.
const IDLE: Duration = Duration::from_micros(300);

/// CPUs within this percentage of the top `cpu_capacity` count as P-cores.
const PCORE_CAPACITY_PCT: u32 = 90;

type JobFn = unsafe fn(*const (), bool, usize);

unsafe fn job_trampoline<F: Fn(bool, usize) + Sync>(ctx: *const (), heavy: bool, task: usize) {
    (*(ctx as *const F))(heavy, task)
}

/// Keeps a word that some threads write from slowing down readers of others.
#[repr(align(128))]
struct Line<T>(T);

struct SharedPool {
    n: usize,
    state: Line<AtomicU64>,
    /// Tasks of the current region that have not finished.
    pending: Line<AtomicU64>,
    /// The region's closure. Constant while tasks are unclaimed.
    func: AtomicPtr<()>,
    ctx: AtomicPtr<()>,
    threads: Mutex<Vec<Option<std::thread::Thread>>>,
    /// Live [`DecodeSpinGuard`]s. Workers doze instead of parking while > 0.
    spin_depth: AtomicUsize,
    /// Serializes regions from concurrent callers.
    region: Mutex<()>,
    /// First panic payload raised by a task of the current region.
    panic: Mutex<Option<Box<dyn Any + Send>>>,
    /// Whether each worker sits on a P-core.
    fast: Vec<bool>,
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

/// Leave half of the E-cores alone. Workers stay awake while they wait, so if
/// they covered every core, whatever else the machine does would take the place
/// of one of them for milliseconds, and the round with it.
fn default_workers(fast: &[bool]) -> usize {
    let slow = fast.iter().filter(|f| !**f).count();
    fast.len() - slow / 2
}

fn pin_thread_to_cpu(cpu: usize) {
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_SET(cpu, &mut set);
        let _ = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}

/// One CPU per worker, lowest numbers first, honouring `LNL_PIN_PCORES` and `LNL_THREADS`.
fn worker_cpus() -> Vec<usize> {
    let mut base = allowed_cpus();
    if env_flag("LNL_PIN_PCORES", false) {
        let caps: Vec<_> = base.iter().map(|&c| cpu_capacity(c)).collect();
        let mut keep = pcore_flags(&caps).into_iter();
        base.retain(|_| keep.next().unwrap_or(true));
    }
    let caps: Vec<_> = base.iter().map(|&c| cpu_capacity(c)).collect();
    let n = env_parse::<usize>("LNL_THREADS").filter(|&v| v > 0).unwrap_or_else(|| default_workers(&pcore_flags(&caps))).clamp(1, 64);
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
            state: Line(AtomicU64::new(0)),
            pending: Line(AtomicU64::new(0)),
            func: AtomicPtr::new(std::ptr::null_mut()),
            ctx: AtomicPtr::new(std::ptr::null_mut()),
            threads: Mutex::new((0..n).map(|_| None).collect()),
            spin_depth: AtomicUsize::new(0),
            region: Mutex::new(()),
            panic: Mutex::new(None),
            fast: is_p,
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
    loop {
        let seen = run_tasks(sp, wid);
        // Until the next region. Other workers claiming tasks may wake us, too.
        let (mut pauses, mut since) = (0, None);
        while sp.state.0.load(Ordering::Acquire) >> REGION == seen >> REGION {
            if pauses < PAUSES {
                pauses += 1;
                std::hint::spin_loop();
                continue;
            }
            let now = sp.state.0.load(Ordering::Acquire);
            if sp.spin_depth.load(Ordering::Relaxed) > 0 {
                since = None;
            } else if since.get_or_insert_with(Instant::now).elapsed() > IDLE {
                // `since` stays: after a spurious wake the worker parks again.
                std::thread::park();
                continue;
            }
            if now >> REGION == seen >> REGION {
                // SAFETY: the pool lives forever.
                unsafe { idle::doze(sp.state.0.as_ptr(), now) };
            }
        }
    }
}

/// Claim and run tasks until none are left. Returns the last state seen.
fn run_tasks(sp: &SharedPool, wid: usize) -> u64 {
    let mut w = sp.state.0.load(Ordering::Acquire);
    loop {
        let (heavy, light) = ((w / HEAVY & COUNT) as usize, (w & COUNT) as usize);
        if heavy + light == 0 {
            return w;
        }
        // Each kind of core prefers its share and then helps with the other.
        let pick_heavy = light == 0 || heavy > 0 && sp.fast[wid];
        let (unit, task) = if pick_heavy { (HEAVY, heavy - 1) } else { (LIGHT, light - 1) };
        // Read before the claim: a successful one proves that the region these
        // belong to was still open, and holds it open from then on.
        let (func, ctx) = (sp.func.load(Ordering::Relaxed), sp.ctx.load(Ordering::Relaxed));
        if let Err(now) = sp.state.0.compare_exchange_weak(w, w - unit, Ordering::AcqRel, Ordering::Acquire) {
            w = now;
            continue;
        }
        let run = AssertUnwindSafe(|| unsafe {
            let func: JobFn = std::mem::transmute(func);
            func(ctx, pick_heavy, task)
        });
        if let Err(payload) = catch_unwind(run) {
            lock(&sp.panic).get_or_insert(payload);
        }
        // The caller may leave, and free the closure, as soon as this is zero.
        sp.pending.0.fetch_sub(1, Ordering::Release);
        w = sp.state.0.load(Ordering::Acquire);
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
        unpark(sp);
    }
    DecodeSpinGuard(())
}

impl Drop for DecodeSpinGuard {
    fn drop(&mut self) {
        pool().spin_depth.fetch_sub(1, Ordering::AcqRel);
    }
}

fn unpark(sp: &SharedPool) {
    for t in lock(&sp.threads)[1..].iter().flatten() {
        t.unpark();
    }
}

/// Run `f(true, t)` for `heavy` and `f(false, t)` for `light` tasks.
fn run_region<F>(sp: &'static SharedPool, heavy: usize, light: usize, f: F)
where
    F: Fn(bool, usize) + Sync,
{
    assert!(heavy <= MAX_TASKS && light <= MAX_TASKS);
    let _region = lock(&sp.region);
    sp.func.store(job_trampoline::<F> as *mut (), Ordering::Relaxed);
    sp.ctx.store(&f as *const F as *mut (), Ordering::Relaxed);
    sp.pending.0.store((heavy + light) as u64, Ordering::Relaxed);
    let region = (sp.state.0.load(Ordering::Relaxed) >> REGION) as u32;
    let word = (region.wrapping_add(1) as u64) << REGION | heavy as u64 * HEAVY | light as u64 * LIGHT;
    sp.state.0.store(word, Ordering::Release);
    if sp.spin_depth.load(Ordering::Relaxed) == 0 {
        unpark(sp);
    }
    IN_REGION.set(true);
    run_tasks(sp, 0);
    IN_REGION.set(false);
    let mut pauses = 0;
    loop {
        let left = sp.pending.0.load(Ordering::Acquire);
        if left == 0 {
            break;
        }
        if pauses < PAUSES {
            pauses += 1;
            std::hint::spin_loop();
        } else {
            // SAFETY: the pool lives forever.
            unsafe { idle::doze(sp.pending.0.as_ptr(), left) };
        }
    }
    let payload = lock(&sp.panic).take();
    if let Some(p) = payload {
        resume_unwind(p);
    }
}

/// Run `f(task)` once for every `task in 0..ntasks` on up to
/// [`num_cpu_threads`] workers. Nested calls run inline on the calling worker.
/// All tasks run even if some panic; the first panic is passed on.
pub fn parallel_for<F>(ntasks: usize, f: F)
where
    F: Fn(usize) + Sync,
{
    if ntasks <= 1 || IN_REGION.get() || pool().n <= 1 {
        (0..ntasks).for_each(f);
        return;
    }
    // Tasks are claimed from the last to the first.
    let per = ntasks.div_ceil(MAX_TASKS);
    let claims = ntasks.div_ceil(per);
    run_region(pool(), 0, claims, |_, c| {
        let first = (claims - 1 - c) * per;
        (first..ntasks.min(first + per)).for_each(&f)
    });
}

/// Asymmetric P/E scheduling: `f(true, t)` for `n_big` heavy tasks, preferably on
/// P-cores, and `f(false, t)` for `n_small` light tasks, preferably on E-cores.
///
/// Attention over 16-row trees uses a 10-row / 6-row split, close to the ~1.6x
/// core-speed ratio, so all eight cores finish together. A core that is out of
/// its own kind of task takes one of the other.
pub fn parallel_for_split<F>(n_big: usize, n_small: usize, f: F)
where
    F: Fn(bool, usize) + Sync,
{
    if n_big + n_small <= 1 || IN_REGION.get() || pool().n <= 1 {
        (0..n_big).for_each(|t| f(true, t));
        (0..n_small).for_each(|t| f(false, t));
        return;
    }
    run_region(pool(), n_big, n_small, f);
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn regions_of_all_sizes_leave_nothing_behind() {
        for round in 0..120usize {
            let hits = hit_counters(1 + ((round * 7 + 3) % (num_cpu_threads() + 4)));
            parallel_for(hits.len(), |t| {
                hits[t].fetch_add(1, Ordering::Relaxed);
            });
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
            let _region = lock(&pool().region);
            assert_eq!(pool().state.0.load(Ordering::Relaxed) & (COUNT * HEAVY | COUNT), 0);
            assert_eq!(pool().pending.0.load(Ordering::Relaxed), 0);
        }
        let hits = hit_counters(MAX_TASKS + 3);
        parallel_for(hits.len(), |t| {
            hits[t].fetch_add(1, Ordering::Relaxed);
        });
        assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
    }

    /// Workers stuck in one task do not keep the others' share from being done.
    #[test]
    fn a_stalled_worker_costs_only_its_task() {
        let n = num_cpu_threads();
        if n < 3 {
            return;
        }
        for _ in 0..20 {
            let done = AtomicUsize::new(0);
            parallel_for_split(4 * n, 4 * n, |heavy, t| {
                if !heavy && t == 0 {
                    // Ends only when all other tasks are done.
                    let start = Instant::now();
                    while done.load(Ordering::Relaxed) < 8 * n - 1 {
                        assert!(start.elapsed() < Duration::from_secs(20));
                        std::thread::yield_now();
                    }
                }
                done.fetch_add(1, Ordering::Relaxed);
            });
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
        assert_eq!(default_workers(&pcore_flags(&caps)), 6);
        assert_eq!(default_workers(&[true; 8]), 8);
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
