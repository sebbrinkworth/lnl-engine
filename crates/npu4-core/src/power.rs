//! Laptop battery & thermal-aware power mode (neuralsplice #2).
//!
//! `PowerMonitor` polls sysfs at most once every 5 seconds and exposes:
//! * `low_cpu_wait` — cap NPU BO busy-wait spinning and fall back to IRQ
//!   `DRM_IOCTL_IVPU_BO_WAIT` (wired through `drm::LOW_CPU_WAIT`).
//! * `defer_stride_disk_cache` — skip intermediate 2048-token stride NVMe
//!   checkpoint writes (keep system-prompt + prompt-end boundaries).
//!
//! A machine counts as hot only after two polls in a row above the limit, so a
//! passing spike does not switch the mode.
//!
//! Both settings only trade latency/energy, never mathematical results: token outputs
//! are bit-for-bit identical in every power mode.

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use crate::drm::LOW_CPU_WAIT;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PowerMode {
    Auto,
    Ac,
    Battery,
}

impl Default for PowerMode {
    fn default() -> Self {
        Self::Auto
    }
}

impl PowerMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "ac" => Ok(Self::Ac),
            "battery" | "bat" | "low" => Ok(Self::Battery),
            other => Err(format!("bad --power-mode {other:?} (expected auto|ac|battery)")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Ac => "ac",
            Self::Battery => "battery",
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PowerStatus {
    pub on_battery: bool,
    pub thermal_hot: bool,
    pub temp_c: f32,
    pub low_cpu_wait: bool,
    pub defer_stride_disk_cache: bool,
}

impl PowerStatus {
    /// `"ac"`, `"battery"` or `"thermal"` (reported in `/metrics` + HUD).
    pub fn state_str(&self) -> &'static str {
        if self.thermal_hot {
            "thermal"
        } else if self.on_battery {
            "battery"
        } else {
            "ac"
        }
    }
}

/// Parse a Linux thermal-zone temperature (typically millidegrees Celsius,
/// some drivers report degrees) into Celsius.
pub fn parse_thermal_temp_c(raw: &str) -> Option<f32> {
    let v: f32 = raw.trim().parse().ok()?;
    if !v.is_finite() {
        return None;
    }
    let c = if v.abs() > 1000.0 { v / 1000.0 } else { v };
    if c.abs() > 200.0 {
        return None;
    }
    Some(c)
}

/// Derive battery state from `(type, status, online)` entries of
/// `/sys/class/power_supply/*`.
pub fn derive_on_battery(supplies: &[(&str, &str, Option<&str>)]) -> bool {
    let mut any_battery = false;
    let mut battery_discharging = false;
    let mut any_ac = false;
    let mut ac_online = false;
    for &(kind, status, online) in supplies {
        if kind.eq_ignore_ascii_case("battery") {
            any_battery = true;
            if status.eq_ignore_ascii_case("discharging") {
                battery_discharging = true;
            }
        } else if let Some(on) = online {
            any_ac = true;
            if on.trim() == "1" {
                ac_online = true;
            }
        }
    }
    if any_ac {
        if ac_online {
            false
        } else {
            battery_discharging
        }
    } else if any_battery {
        battery_discharging
    } else {
        false
    }
}

fn read_trim(path: &Path) -> Option<String> {
    std::fs::read_to_string(path).ok().map(|s| s.trim().to_string())
}

fn scan_sysfs(root: &Path) -> (bool, f32) {
    let mut supply_rows: Vec<(String, String, Option<String>)> = Vec::new();
    if let Ok(rd) = std::fs::read_dir(root.join("power_supply")) {
        for ent in rd.flatten() {
            let p = ent.path();
            let kind = read_trim(&p.join("type")).unwrap_or_default();
            let status = read_trim(&p.join("status")).unwrap_or_default();
            let online = read_trim(&p.join("online"));
            if !kind.is_empty() || !status.is_empty() || online.is_some() {
                supply_rows.push((kind, status, online));
            }
        }
    }
    let refs: Vec<(&str, &str, Option<&str>)> = supply_rows
        .iter()
        .map(|(k, s, o)| (k.as_str(), s.as_str(), o.as_deref()))
        .collect();
    let on_battery = derive_on_battery(&refs);

    let mut temp_c = 0.0f32;
    if let Ok(rd) = std::fs::read_dir(root.join("thermal")) {
        for ent in rd.flatten() {
            let name = ent.file_name();
            let name = name.to_string_lossy();
            if !name.starts_with("thermal_zone") {
                continue;
            }
            if let Some(raw) = read_trim(&ent.path().join("temp")) {
                if let Some(c) = parse_thermal_temp_c(&raw) {
                    if c > temp_c {
                        temp_c = c;
                    }
                }
            }
        }
    }
    (on_battery, temp_c)
}

pub struct PowerMonitor {
    mode: PowerMode,
    sysfs_root: PathBuf,
    thermal_limit_c: f32,
    last_poll: Option<Instant>,
    /// The last poll was above the limit.
    was_hot: bool,
    cached: PowerStatus,
}

impl PowerMonitor {
    pub fn new(mode: PowerMode) -> Self {
        let thermal_limit_c = std::env::var("LNL_THERMAL_C")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|v| *v > 0.0 && *v < 150.0)
            .unwrap_or(80.0);
        Self {
            mode,
            sysfs_root: PathBuf::from("/sys/class"),
            thermal_limit_c,
            last_poll: None,
            was_hot: false,
            cached: PowerStatus::default(),
        }
    }

    pub fn with_sysfs_root(mut self, root: PathBuf) -> Self {
        self.sysfs_root = root;
        self
    }

    pub fn with_thermal_limit(mut self, limit_c: f32) -> Self {
        self.thermal_limit_c = limit_c;
        self
    }

    pub fn mode(&self) -> PowerMode {
        self.mode
    }

    pub fn set_mode(&mut self, mode: PowerMode) {
        if self.mode != mode {
            self.mode = mode;
            self.last_poll = None;
        }
    }

    pub fn status(&self) -> PowerStatus {
        self.cached
    }

    /// Poll sysfs at most every 5 seconds and update the global
    /// `drm::LOW_CPU_WAIT` flag.
    pub fn poll(&mut self, now: Instant) -> PowerStatus {
        let due = match self.last_poll {
            None => true,
            Some(t) => now.saturating_duration_since(t) >= Duration::from_secs(5),
        };
        if due {
            self.refresh(now);
        }
        self.cached
    }

    pub fn poll_now(&mut self) -> PowerStatus {
        self.refresh(Instant::now());
        self.cached
    }

    /// The state right now, for reports. Changes nothing: a measurement must not
    /// switch the wait mode it is measuring.
    pub fn observe(&self) -> PowerStatus {
        self.read(true)
    }

    fn read(&self, confirmed: bool) -> PowerStatus {
        let (derived_battery, temp_c) = scan_sysfs(&self.sysfs_root);
        let on_battery = match self.mode {
            PowerMode::Auto => derived_battery,
            PowerMode::Ac => false,
            PowerMode::Battery => true,
        };
        let thermal_hot = temp_c >= self.thermal_limit_c && confirmed;
        let low_cpu_wait = on_battery || thermal_hot;
        PowerStatus { on_battery, thermal_hot, temp_c, low_cpu_wait, defer_stride_disk_cache: low_cpu_wait }
    }

    fn refresh(&mut self, now: Instant) {
        self.cached = self.read(self.was_hot);
        self.was_hot = self.cached.temp_c >= self.thermal_limit_c;
        LOW_CPU_WAIT.store(self.cached.low_cpu_wait, Ordering::Relaxed);
        self.last_poll = Some(now);
    }
}

/// Averages over a measured stretch, sampled while it ran.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Conditions {
    pub samples: usize,
    pub npu_mhz_mean: f64,
    pub npu_mhz_max: f64,
    /// CPU package.
    pub temp_c_mean: f64,
    pub temp_c_max: f64,
    /// Clock of the first CPU, a P-core.
    pub cpu_mhz_mean: f64,
    /// Package power. Most systems let only root read it.
    pub package_w: Option<f64>,
    /// Times the package was throttled for its temperature.
    pub throttled: u64,
}

fn number(path: &Path) -> Option<f64> {
    read_trim(path)?.parse().ok()
}

/// Samples clocks, temperature and power in the background until it is stopped.
pub struct Sampler {
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    thread: std::thread::JoinHandle<Conditions>,
}

impl Sampler {
    /// A thread may be pinned to the CPU of its parent, where it would disturb
    /// what is measured, so the sampler allows itself all CPUs.
    pub fn start(period: Duration) -> Self {
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stopped = stop.clone();
        let thread = std::thread::spawn(move || {
            // SAFETY: a zeroed set is empty, and the kernel ignores missing CPUs.
            unsafe {
                let mut all: libc::cpu_set_t = std::mem::zeroed();
                (0..libc::CPU_SETSIZE as usize).for_each(|c| libc::CPU_SET(c, &mut all));
                libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &all);
            }
            sample(&stopped, period)
        });
        Self { stop, thread }
    }

    pub fn stop(self) -> Conditions {
        self.stop.store(true, Ordering::Relaxed);
        self.thread.thread().unpark();
        self.thread.join().unwrap_or_default()
    }
}

fn sample(stop: &std::sync::atomic::AtomicBool, period: Duration) -> Conditions {
    let package = std::fs::read_dir("/sys/class/thermal").ok().and_then(|zones| {
        let mut zones = zones.flatten().map(|z| z.path());
        zones.find(|z| read_trim(&z.join("type")).as_deref() == Some("x86_pkg_temp"))
    });
    let temp = || number(&package.as_ref()?.join("temp")).map(|t| t / 1e3);
    let energy = || number(Path::new("/sys/class/powercap/intel-rapl:0/energy_uj"));
    let throttled = || number(Path::new("/sys/devices/system/cpu/cpu0/thermal_throttle/package_throttle_count")).unwrap_or(0.0);
    let (start, first_energy, first_throttled) = (Instant::now(), energy(), throttled());
    let mut c = Conditions::default();
    loop {
        std::thread::park_timeout(period);
        let last = stop.load(Ordering::Relaxed);
        let npu = number(Path::new("/sys/class/accel/accel0/device/npu_current_frequency_mhz")).unwrap_or(0.0);
        let (t, cpu) = (temp().unwrap_or(0.0), number(Path::new("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")).unwrap_or(0.0));
        c.samples += 1;
        c.npu_mhz_mean += npu;
        c.npu_mhz_max = c.npu_mhz_max.max(npu);
        c.temp_c_mean += t;
        c.temp_c_max = c.temp_c_max.max(t);
        c.cpu_mhz_mean += cpu / 1e3;
        if last {
            break;
        }
    }
    for mean in [&mut c.npu_mhz_mean, &mut c.temp_c_mean, &mut c.cpu_mhz_mean] {
        *mean /= c.samples as f64;
    }
    c.package_w = first_energy.zip(energy()).filter(|(a, b)| b > a).map(|(a, b)| (b - a) * 1e-6 / start.elapsed().as_secs_f64());
    c.throttled = (throttled() - first_throttled) as u64;
    c
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_root(tag: &str) -> PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!("lnl_power_test_{}_{}", std::process::id(), tag));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(p.join("power_supply/BAT0")).unwrap();
        std::fs::create_dir_all(p.join("power_supply/AC")).unwrap();
        std::fs::create_dir_all(p.join("thermal/thermal_zone0")).unwrap();
        p
    }

    #[test]
    fn samplers_stop_at_once() {
        let t = Instant::now();
        let c = Sampler::start(Duration::from_secs(60)).stop();
        assert!(c.samples >= 1 && t.elapsed() < Duration::from_secs(10));
    }

    #[test]
    fn power_mode_parsing() {
        assert_eq!(PowerMode::parse("auto").unwrap(), PowerMode::Auto);
        assert_eq!(PowerMode::parse("AC").unwrap(), PowerMode::Ac);
        assert_eq!(PowerMode::parse(" battery ").unwrap(), PowerMode::Battery);
        assert!(PowerMode::parse("turbo").is_err());
        assert_eq!(PowerMode::Auto.as_str(), "auto");
        assert_eq!(PowerMode::Battery.as_str(), "battery");
    }

    #[test]
    fn sysfs_status_parsing_and_modes() {
        assert_eq!(parse_thermal_temp_c("45000\n"), Some(45.0));
        assert_eq!(parse_thermal_temp_c("62"), Some(62.0));
        assert_eq!(parse_thermal_temp_c("bad"), None);
        assert!(parse_thermal_temp_c("999999").is_none());

        assert!(!derive_on_battery(&[("Battery", "Charging", None), ("Mains", "", Some("1"))]));
        assert!(!derive_on_battery(&[("Battery", "Discharging", None), ("Mains", "", Some("1"))]));
        assert!(derive_on_battery(&[("Battery", "Discharging", None), ("Mains", "", Some("0"))]));
        assert!(derive_on_battery(&[("Battery", "Discharging", None)]));

        let root = tmp_root("ac");
        std::fs::write(root.join("power_supply/BAT0/type"), "Battery\n").unwrap();
        std::fs::write(root.join("power_supply/BAT0/status"), "Discharging\n").unwrap();
        std::fs::write(root.join("power_supply/AC/type"), "Mains\n").unwrap();
        std::fs::write(root.join("power_supply/AC/online"), "1\n").unwrap();
        std::fs::write(root.join("thermal/thermal_zone0/temp"), "48000\n").unwrap();

        let mut mon = PowerMonitor::new(PowerMode::Auto)
            .with_sysfs_root(root.clone())
            .with_thermal_limit(80.0);
        let st = mon.poll_now();
        assert!(!st.on_battery, "AC online should win over battery status");
        assert!(!st.thermal_hot);
        assert!((st.temp_c - 48.0).abs() < 1e-3);
        assert!(!st.low_cpu_wait && !st.defer_stride_disk_cache);
        assert_eq!(st.state_str(), "ac");

        // Unplug AC -> battery low-CPU + deferred stride writes.
        std::fs::write(root.join("power_supply/AC/online"), "0\n").unwrap();
        let t0 = Instant::now();
        let st = mon.poll(t0 + Duration::from_secs(1));
        assert!(!st.on_battery, "poll throttled within 5s");
        let st = mon.poll(t0 + Duration::from_secs(6));
        assert!(st.on_battery);
        assert!(st.low_cpu_wait && st.defer_stride_disk_cache);
        assert_eq!(st.state_str(), "battery");
        assert!(LOW_CPU_WAIT.load(Ordering::Relaxed));

        // Forced AC overrides the unplugged battery reading.
        let mut ac = PowerMonitor::new(PowerMode::Ac)
            .with_sysfs_root(root.clone())
            .with_thermal_limit(80.0);
        let st = ac.poll_now();
        assert!(!st.on_battery && !st.low_cpu_wait);
        assert!(!LOW_CPU_WAIT.load(Ordering::Relaxed));

        // Thermal hot switches to low-CPU wait even when AC is online.
        std::fs::write(root.join("power_supply/AC/online"), "1\n").unwrap();
        std::fs::write(root.join("thermal/thermal_zone0/temp"), "91000\n").unwrap();
        let mut hot = PowerMonitor::new(PowerMode::Auto)
            .with_sysfs_root(root.clone())
            .with_thermal_limit(80.0);
        assert!(hot.observe().thermal_hot);
        assert!(!LOW_CPU_WAIT.load(Ordering::Relaxed), "observing changes nothing");
        assert!(!hot.poll_now().low_cpu_wait, "one hot reading may be a spike");
        let st = hot.poll_now();
        assert!(st.thermal_hot && st.low_cpu_wait);
        std::fs::write(root.join("thermal/thermal_zone0/temp"), "60000\n").unwrap();
        assert!(!hot.poll_now().low_cpu_wait, "cooling down counts at once");
        std::fs::write(root.join("thermal/thermal_zone0/temp"), "91000\n").unwrap();
        hot.poll_now();
        let st = hot.poll_now();
        assert_eq!(st.state_str(), "thermal");
        assert!((st.temp_c - 91.0).abs() < 1e-3);

        // Forced battery overrides AC-online.
        let mut bat = PowerMonitor::new(PowerMode::Battery)
            .with_sysfs_root(root.clone())
            .with_thermal_limit(120.0);
        let st = bat.poll_now();
        assert!(st.on_battery && st.low_cpu_wait && !st.thermal_hot);
        assert_eq!(st.state_str(), "battery");
        LOW_CPU_WAIT.store(false, Ordering::Relaxed);
        let _ = std::fs::remove_dir_all(&root);
    }
}
