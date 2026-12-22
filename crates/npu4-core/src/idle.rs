//! Waiting for a word of memory to change, without burning the core.
//!
//! With WAITPKG (`umonitor` and `umwait`) the core dozes until another agent,
//! a core or the NPU, writes to the word's cache line. Elsewhere this is a
//! `pause`. Either way the thread stays runnable and a wait step is bounded, so
//! callers loop.

use std::sync::OnceLock;

/// Bound of one doze in TSC cycles, about 30 us. The kernel has its own limit.
#[cfg(target_arch = "x86_64")]
const DOZE_CYCLES: u64 = 100_000;

/// The depth asked for with `LNL_UMWAIT`: 0 for `pause` only, 1 for C0.1, which
/// wakes faster, 2 for C0.2, which saves more. Zero on CPUs without WAITPKG.
pub fn depth() -> u32 {
    static DEPTH: OnceLock<u32> = OnceLock::new();
    *DEPTH.get_or_init(|| if has_waitpkg() { crate::env::env_parse("LNL_UMWAIT").unwrap_or(1).min(2) } else { 0 })
}

/// CPUID leaf 7, ECX bit 5.
pub fn has_waitpkg() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{__cpuid, __cpuid_count};
        // Safe to call in newer versions of Rust.
        #[allow(unused_unsafe)]
        unsafe {
            __cpuid(0).eax >= 7 && __cpuid_count(7, 0).ecx >> 5 & 1 != 0
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// Wait a moment, less if `*word` differs from `seen` or is written meanwhile.
///
/// # Safety
/// `word` must be valid for volatile reads.
#[inline]
pub unsafe fn doze(word: *const u64, seen: u64) {
    #[cfg(target_arch = "x86_64")]
    {
        let depth = depth();
        if depth > 0 {
            std::arch::asm!("umonitor {0}", in(reg) word, options(nostack, preserves_flags));
            // A write before the monitor was armed would not wake us.
            if word.read_volatile() == seen {
                let until = std::arch::x86_64::_rdtsc() + DOZE_CYCLES;
                // Bit 0 of the operand picks C0.1.
                std::arch::asm!(
                    "umwait {0:e}",
                    in(reg) 2 - depth,
                    in("eax") until as u32,
                    in("edx") (until >> 32) as u32,
                    options(nostack)
                );
            }
            return;
        }
    }
    let _ = (word, seen);
    std::hint::spin_loop();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Duration, Instant};

    #[test]
    fn dozing_ends_by_itself_and_with_a_write() {
        let word = AtomicU64::new(0);
        let t = Instant::now();
        // SAFETY: a live atomic.
        unsafe { doze(word.as_ptr(), 0) };
        unsafe { doze(word.as_ptr(), 1) };
        assert!(t.elapsed() < Duration::from_secs(1));
        std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(Duration::from_millis(5));
                word.store(1, Ordering::Release);
            });
            while word.load(Ordering::Acquire) == 0 {
                unsafe { doze(word.as_ptr(), 0) };
            }
        });
    }
}
