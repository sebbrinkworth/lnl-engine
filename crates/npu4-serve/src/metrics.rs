//! Server telemetry as served by `/metrics` and drawn by the HUD.

use std::sync::{Arc, RwLock};
use std::time::Instant;

use npu4_core::json::{parse_str, JsonValue};
use npu4_core::power::PowerStatus;

/// A value stored in a JSON object member.
trait Field: Sized {
    fn to_json(&self) -> JsonValue;
    fn from_json(v: &JsonValue) -> Option<Self>;
}

macro_rules! number_field {
    ($($t:ty),*) => {$(
        impl Field for $t {
            fn to_json(&self) -> JsonValue {
                let v = *self as f64;
                JsonValue::Number(if v.is_finite() { v } else { 0.0 })
            }
            fn from_json(v: &JsonValue) -> Option<Self> {
                v.as_f64().map(|v| v as $t)
            }
        }
    )*};
}
number_field!(f64, u64, usize);

impl Field for bool {
    fn to_json(&self) -> JsonValue {
        JsonValue::Bool(*self)
    }
    fn from_json(v: &JsonValue) -> Option<Self> {
        v.as_bool()
    }
}

impl Field for String {
    fn to_json(&self) -> JsonValue {
        JsonValue::String(self.clone())
    }
    fn from_json(v: &JsonValue) -> Option<Self> {
        v.as_str().map(str::to_string)
    }
}

impl<T: Field> Field for Option<T> {
    fn to_json(&self) -> JsonValue {
        self.as_ref().map_or(JsonValue::Null, T::to_json)
    }
    fn from_json(v: &JsonValue) -> Option<Self> {
        Some(T::from_json(v))
    }
}

impl<T: Field> Field for Vec<T> {
    fn to_json(&self) -> JsonValue {
        JsonValue::Array(self.iter().map(T::to_json).collect())
    }
    fn from_json(v: &JsonValue) -> Option<Self> {
        v.as_arr().map(|a| a.iter().filter_map(T::from_json).collect())
    }
}

/// A struct that maps to a JSON object with one member per field. Missing
/// members read as defaults, so older and newer HUDs can talk to a server.
macro_rules! json_struct {
    ($(#[$m:meta])* $name:ident { $($(#[$fm:meta])* $field:ident: $t:ty,)* }) => {
        $(#[$m])*
        #[derive(Clone, Debug, Default, PartialEq)]
        pub struct $name { $($(#[$fm])* pub $field: $t,)* }

        impl Field for $name {
            fn to_json(&self) -> JsonValue {
                JsonValue::Object(vec![$((stringify!($field).to_string(), self.$field.to_json()),)*])
            }
            fn from_json(v: &JsonValue) -> Option<Self> {
                v.is_object().then(|| Self {
                    $($field: v.get(stringify!($field)).and_then(Field::from_json).unwrap_or_default(),)*
                })
            }
        }
    };
}

json_struct!(SlotMetrics {
    id: usize,
    tokens: usize,
    hits: u64,
    evictions: u64,
    state_mb: f64,
    last_used_ms: u64,
});

json_struct!(MetricsSnapshot {
    model: String,
    backend: String,
    pack: String,
    /// Drafter name; empty without one.
    drafter: String,
    tree_nodes: usize,
    /// `idle`, `prefill` or `decode`.
    phase: String,
    uptime_s: f64,
    decode_tok_s: f64,
    prefill_tok_s: f64,
    /// Tokens per decode pass, averaged over the current response.
    accept_len: f64,
    round_ms: f64,
    npu_ms: f64,
    cpu_ms: f64,
    draft_ms: f64,
    vision_ms: f64,
    rss_mb: f64,
    peak_rss_mb: f64,
    swap_bytes: u64,
    total_requests: u64,
    total_prompt_tokens: u64,
    total_completion_tokens: u64,
    cache_hits: u64,
    cache_misses: u64,
    disk_hits: u64,
    disk_mb: f64,
    cached_tokens: u64,
    prefill_done: usize,
    prefill_total: usize,
    active_slot: Option<usize>,
    last_preview: String,
    spec_rounds: u64,
    spec_accepted: u64,
    grammar_masked_steps: u64,
    power_state: String,
    temp_c: f64,
    low_cpu_wait: bool,
    slots: Vec<SlotMetrics>,
});

impl MetricsSnapshot {
    pub fn to_json_string(&self) -> String {
        self.to_json().to_json_string()
    }

    pub fn from_json_str(s: &str) -> Option<Self> {
        parse_str(s).ok().as_ref().and_then(Self::from_json)
    }

    pub fn set_power(&mut self, p: &PowerStatus) {
        self.power_state = p.state_str().to_string();
        self.temp_c = p.temp_c as f64;
        self.low_cpu_wait = p.low_cpu_wait;
    }
}

/// Shared, live snapshot.
#[derive(Clone)]
pub struct Metrics {
    shared: Arc<RwLock<MetricsSnapshot>>,
    start: Instant,
}

impl Metrics {
    pub fn new(initial: MetricsSnapshot) -> Self {
        Self { shared: Arc::new(RwLock::new(initial)), start: Instant::now() }
    }

    pub fn update(&self, f: impl FnOnce(&mut MetricsSnapshot)) {
        f(&mut self.shared.write().unwrap_or_else(|e| e.into_inner()));
    }

    /// Current values with uptime and memory use filled in.
    pub fn read(&self) -> MetricsSnapshot {
        let mut s = self.shared.read().unwrap_or_else(|e| e.into_inner()).clone();
        let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
        let kb = |field: &str| -> u64 {
            let value = status.lines().find_map(|l| l.strip_prefix(field));
            value.and_then(|v| v.split_whitespace().next()?.parse().ok()).unwrap_or(0)
        };
        s.uptime_s = self.start.elapsed().as_secs_f64();
        s.rss_mb = kb("VmRSS:") as f64 / 1024.0;
        s.peak_rss_mb = kb("VmHWM:") as f64 / 1024.0;
        s.swap_bytes = kb("VmSwap:") * 1024;
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metrics_snapshot_json_roundtrip() {
        let mut s = crate::hud::demo_snapshot();
        s.last_preview = "quote \" and \u{e9}\n".into();
        s.active_slot = None;
        assert_eq!(MetricsSnapshot::from_json_str(&s.to_json_string()).unwrap(), s);
        s.active_slot = Some(1);
        s.accept_len = f64::NAN;
        let back = MetricsSnapshot::from_json_str(&s.to_json_string()).unwrap();
        assert_eq!((back.active_slot, back.accept_len), (Some(1), 0.0));
        // Unknown and missing members are fine; other types are not a snapshot.
        assert_eq!(MetricsSnapshot::from_json_str(r#"{"new":1,"tree_nodes":3}"#).unwrap().tree_nodes, 3);
        assert!(MetricsSnapshot::from_json_str("[]").is_none());
    }

    #[test]
    fn live_values_come_from_the_process() {
        let m = Metrics::new(MetricsSnapshot::default());
        m.update(|s| s.total_requests += 1);
        let s = m.read();
        assert!(s.rss_mb > 0.0 && s.peak_rss_mb >= s.rss_mb && s.total_requests == 1);
    }
}
