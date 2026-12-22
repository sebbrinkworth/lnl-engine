//! What happened during a measured stretch of work: named durations reported by
//! whoever did the work, and the operating system's counters.
//!
//! Recording is off unless a measurement turns it on, and costs one relaxed load
//! then.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Event {
    pub kind: &'static str,
    /// Which one of its kind, e.g. the layer.
    pub id: usize,
    pub ms: f64,
}

static ON: AtomicBool = AtomicBool::new(false);
static EVENTS: Mutex<Vec<Event>> = Mutex::new(Vec::new());

/// Start or stop recording. Either way, forget what was recorded.
pub fn record(on: bool) {
    ON.store(on, Ordering::Relaxed);
    take();
}

pub fn event(kind: &'static str, id: usize, ms: f64) {
    if ON.load(Ordering::Relaxed) {
        EVENTS.lock().unwrap_or_else(|e| e.into_inner()).push(Event { kind, id, ms });
    }
}

/// Events since the last call, in order.
pub fn take() -> Vec<Event> {
    std::mem::take(&mut EVENTS.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Page faults and context switches so far.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Usage {
    pub minor_faults: u64,
    pub major_faults: u64,
    pub voluntary_switches: u64,
    /// The scheduler took the CPU away.
    pub involuntary_switches: u64,
}

impl Usage {
    fn of(who: i32) -> Self {
        // SAFETY: plain integers, filled by the call.
        let r = unsafe {
            let mut r: libc::rusage = std::mem::zeroed();
            libc::getrusage(who, &mut r);
            r
        };
        Self {
            minor_faults: r.ru_minflt as u64,
            major_faults: r.ru_majflt as u64,
            voluntary_switches: r.ru_nvcsw as u64,
            involuntary_switches: r.ru_nivcsw as u64,
        }
    }

    /// Of the calling thread.
    pub fn thread() -> Self {
        Self::of(libc::RUSAGE_THREAD)
    }

    /// Of all threads of the process together.
    pub fn process() -> Self {
        Self::of(libc::RUSAGE_SELF)
    }

    pub fn since(self, before: Self) -> Self {
        Self {
            minor_faults: self.minor_faults - before.minor_faults,
            major_faults: self.major_faults - before.major_faults,
            voluntary_switches: self.voluntary_switches - before.voluntary_switches,
            involuntary_switches: self.involuntary_switches - before.involuntary_switches,
        }
    }

    /// Of every live thread, by name.
    pub fn threads() -> Vec<(String, Self)> {
        let Ok(tasks) = std::fs::read_dir("/proc/self/task") else { return Vec::new() };
        let mut all: Vec<_> = tasks.flatten().filter_map(|t| read_task(&t.path())).collect();
        all.sort_by(|a, b| a.0.cmp(&b.0));
        all
    }
}

fn read_task(dir: &std::path::Path) -> Option<(String, Usage)> {
    let stat = std::fs::read_to_string(dir.join("stat")).ok()?;
    let (head, tail) = stat.rsplit_once(')')?;
    let fields: Vec<&str> = tail.split_whitespace().collect();
    let status = std::fs::read_to_string(dir.join("status")).ok()?;
    let switches = |name: &str| status.lines().find_map(|l| l.strip_prefix(name)?.trim().parse().ok()).unwrap_or(0);
    let usage = Usage {
        minor_faults: fields.get(7)?.parse().ok()?,
        major_faults: fields.get(9)?.parse().ok()?,
        voluntary_switches: switches("voluntary_ctxt_switches:"),
        involuntary_switches: switches("nonvoluntary_ctxt_switches:"),
    };
    Some((head.split_once('(')?.1.to_string(), usage))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn events_are_kept_only_while_recording() {
        event("early", 0, 1.0);
        record(true);
        event("block", 3, 0.5);
        assert_eq!(take(), [Event { kind: "block", id: 3, ms: 0.5 }]);
        record(false);
        event("late", 0, 1.0);
        assert!(take().is_empty());
    }

    #[test]
    fn faults_are_counted() {
        let (thread, process) = (Usage::thread(), Usage::process());
        let page = std::hint::black_box(vec![1u8; 8 << 20]);
        assert!(Usage::thread().since(thread).minor_faults > 0 && page[0] == 1);
        assert!(Usage::process().since(process).minor_faults > 0);
        assert!(Usage::threads().iter().any(|t| t.1.minor_faults > 0));
    }
}
