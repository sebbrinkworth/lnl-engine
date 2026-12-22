//! Draft-length policies for suffix-lookup speculation.
//!
//! [`SpecBandit`] maximizes measured tokens/ms per draft length, with
//! exponential backoff, a repetition-loop veto and persisted calibration.
//! [`ConfidenceScheduler`] is the simpler acceptance-EWMA policy.

use npu4_core::json::{parse_str, JsonValue};

use crate::lookup::SuffixMatcher;

#[derive(Clone, Debug)]
pub struct SchedulerConfig {
    pub min_match_len: usize,
    pub min_ewma: f32,
    pub low_cap_ewma: f32,
    pub low_cap_k: usize,
    pub high_cap_ewma: f32,
    pub high_cap_k: usize,
    pub max_k: usize,
    pub ewma_alpha: f32,
    pub initial_ewma: f32,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            min_match_len: 3,
            min_ewma: 0.20,
            low_cap_ewma: 0.35,
            low_cap_k: 3,
            high_cap_ewma: 0.60,
            high_cap_k: 4,
            max_k: 5,
            ewma_alpha: 0.20,
            initial_ewma: 0.75,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct SchedulerStats {
    pub queries: u64,
    pub verifies: u64,
    pub skipped_low_match: u64,
    pub skipped_low_ewma: u64,
    pub skipped_short_continuation: u64,
    pub drafted: u64,
    pub accepted: u64,
    pub skipped_repeat: u64,
    pub k_hist: [u64; 6],
}

impl SchedulerStats {
    pub fn acceptance_rate(&self) -> f64 {
        if self.drafted == 0 {
            0.0
        } else {
            self.accepted as f64 / self.drafted as f64
        }
    }
}

pub struct ConfidenceScheduler {
    pub cfg: SchedulerConfig,
    ewma: f32,
    pub stats: SchedulerStats,
}

impl Default for ConfidenceScheduler {
    fn default() -> Self {
        Self::new(SchedulerConfig::default())
    }
}

impl ConfidenceScheduler {
    pub fn new(cfg: SchedulerConfig) -> Self {
        let ewma = cfg.initial_ewma;
        Self {
            cfg,
            ewma,
            stats: SchedulerStats::default(),
        }
    }

    pub fn ewma(&self) -> f32 {
        self.ewma
    }

    pub fn reset(&mut self) {
        self.ewma = self.cfg.initial_ewma;
        self.stats = SchedulerStats::default();
    }

    /// Choose draft length K in {0, 2, 3, 4, 5}.
    pub fn choose_k(&mut self, match_len: usize, available: usize) -> usize {
        self.stats.queries += 1;
        let min_n = self.cfg.min_match_len;
        if match_len < min_n {
            self.stats.skipped_low_match += 1;
            self.stats.k_hist[0] += 1;
            return 0;
        }
        if self.ewma < self.cfg.min_ewma {
            self.stats.skipped_low_ewma += 1;
            self.stats.k_hist[0] += 1;
            return 0;
        }
        let base = match_len
            .saturating_sub(1)
            .clamp(2, self.cfg.max_k.max(2));
        let cap = if self.ewma >= self.cfg.high_cap_ewma {
            self.cfg.max_k
        } else if self.ewma >= self.cfg.low_cap_ewma {
            self.cfg.high_cap_k.min(self.cfg.max_k)
        } else {
            self.cfg.low_cap_k.min(self.cfg.max_k)
        };
        let mut k = base.min(cap).min(available);
        if k < 2 {
            self.stats.skipped_short_continuation += 1;
            self.stats.k_hist[0] += 1;
            return 0;
        }
        if !(2..=5).contains(&k) {
            k = 2;
        }
        self.stats.k_hist[k] += 1;
        k
    }

    pub fn propose(
        &mut self,
        matcher: &mut SuffixMatcher,
        hist: &[u32],
        max_lookup: usize,
    ) -> (Vec<u32>, usize) {
        let r = matcher.lookup(hist, max_lookup);
        let k = self.choose_k(r.match_len, r.tokens.len());
        if k == 0 {
            (Vec::new(), 0)
        } else {
            (r.tokens[..k].to_vec(), k)
        }
    }

    pub fn on_verify_result(&mut self, drafted: usize, accepted: usize) {
        if drafted == 0 {
            return;
        }
        let acc = accepted.min(drafted) as f32 / drafted as f32;
        let a = self.cfg.ewma_alpha.clamp(0.01, 1.0);
        self.ewma = (1.0 - a) * self.ewma + a * acc;
        self.stats.verifies += 1;
        self.stats.drafted += drafted as u64;
        self.stats.accepted += accepted.min(drafted) as u64;
    }
}


// ---------------------------------------------------------------------------
// Adaptive tokens/ms speculation bandit
// ---------------------------------------------------------------------------

/// Detect a short-period repetition loop at the tail of generated tokens.
/// Returns true when the last `3*p` tokens repeat a period `p` in `1..=8`.
pub fn repetition_loop_veto(tail: &[u32]) -> bool {
    let len = tail.len();
    let max_p = 8usize.min(len / 3);
    for p in 1..=max_p {
        let start = len - 3 * p;
        let mut ok = true;
        for i in 0..p {
            let a = tail[start + i];
            if tail[start + p + i] != a || tail[start + 2 * p + i] != a {
                ok = false;
                break;
            }
        }
        if ok {
            return true;
        }
    }
    false
}

/// Maximum allowed draft length K for an exact suffix match length.
#[inline]
pub fn cap_for_match(match_len: usize) -> usize {
    match match_len {
        0..=2 => 0,
        3 => 3,
        4..=5 => 4,
        _ => 5,
    }
}

/// Adaptive `tokens/ms` speculative bandit with exponential backoff,
/// repetition-loop veto and JSON calibration persistence.
pub struct SpecBandit {
    pub cfg: SchedulerConfig,
    /// Discounted EWMA round wall time in milliseconds for K = 0..=5.
    pub round_ms: [f32; 6],
    /// Discounted EWMA useful tokens emitted per millisecond for K = 0..=5.
    pub tok_per_ms: [f32; 6],
    pub stats: SchedulerStats,
    alpha: f32,
    /// Draft lengths whose `round_ms` was measured rather than guessed.
    measured: [bool; 6],
    consecutive_zero: u32,
    backoff_remaining: u64,
    backoff_next: u32,
    calib_path: Option<std::path::PathBuf>,
    dirty: bool,
    last_save: Option<std::time::Instant>,
    updates_since_save: u32,
}

impl SpecBandit {
    pub fn new(max_k: usize) -> Self {
        let cfg = SchedulerConfig {
            max_k: max_k.clamp(1, 5),
            ..Default::default()
        };
        let mut s = Self {
            cfg,
            round_ms: [30.0; 6],
            tok_per_ms: [0.0; 6],
            stats: SchedulerStats::default(),
            alpha: 0.25,
            measured: [false; 6],
            consecutive_zero: 0,
            backoff_remaining: 0,
            backoff_next: 1,
            calib_path: None,
            dirty: false,
            last_save: None,
            updates_since_save: 0,
        };
        s.init_priors();
        s
    }

    fn init_priors(&mut self) {
        // Fresh prior: verify with K drafts costs ~6% more per draft, and
        // draft acceptance is assumed high until measured otherwise.
        if !self.round_ms[0].is_finite() || self.round_ms[0] <= 0.0 {
            self.round_ms[0] = 30.0;
        }
        let base_ms = self.round_ms[0];
        for k in 1..=5 {
            self.round_ms[k] = base_ms * (1.0 + 0.06 * k as f32);
        }
        self.tok_per_ms_from_round_ms();
    }

    fn tok_per_ms_from_round_ms(&mut self) {
        let ms0 = self.round_ms[0].max(0.001);
        self.tok_per_ms[0] = 1.0 / ms0;
        for k in 1..=5 {
            let ms = self.round_ms[k].max(0.001);
            self.tok_per_ms[k] = (1.0 + 0.75 * k as f32) / ms;
        }
    }

    /// Per-model persistence path: `$HOME/.cache/lnl-engine/<model>-spec.json`.
    pub fn default_calib_path(model: &str) -> Option<std::path::PathBuf> {
        let home = std::env::var_os("HOME")?;
        Some(
            std::path::PathBuf::from(home)
                .join(".cache")
                .join("lnl-engine")
                .join(format!("{model}-spec.json")),
        )
    }

    pub fn with_calib_path(mut self, path: std::path::PathBuf) -> Self {
        self.calib_path = Some(path);
        self
    }

    /// Load `round_ms[0..=5]` JSON calibration; errors are ignored.
    pub fn load_calibration(&mut self) -> bool {
        let path = match &self.calib_path {
            Some(p) => p.clone(),
            None => return false,
        };
        let txt = match std::fs::read_to_string(&path) {
            Ok(t) => t,
            Err(_) => return false,
        };
        let v = match parse_str(&txt) {
            Ok(v) => v,
            Err(_) => return false,
        };
        let arr = match v.get("round_ms").and_then(|x| x.as_arr()) {
            Some(a) => a,
            None => return false,
        };
        let mut loaded = [0f32; 6];
        let mut n = 0usize;
        for x in arr.iter().take(6) {
            match x.as_f64() {
                Some(f) if f.is_finite() && f > 0.0 && f < 1e6 => {
                    loaded[n] = f as f32;
                    n += 1;
                }
                _ => return false,
            }
        }
        if n != 6 {
            return false;
        }
        self.round_ms = loaded;
        self.measured = [true; 6];
        self.tok_per_ms_from_round_ms();
        self.dirty = false;
        true
    }

    /// Persist `round_ms[0..=5]` as plain JSON; errors are ignored.
    pub fn save_calibration(&mut self) -> bool {
        let path = match &self.calib_path {
            Some(p) => p.clone(),
            None => return false,
        };
        if let Some(parent) = path.parent() {
            if std::fs::create_dir_all(parent).is_err() {
                return false;
            }
        }
        let arr = self
            .round_ms
            .iter()
            .map(|&x| JsonValue::Number(if x.is_finite() && x > 0.0 { x as f64 } else { 0.0 }))
            .collect();
        let obj = JsonValue::Object(vec![
            ("version".into(), JsonValue::Number(1.0)),
            ("round_ms".into(), JsonValue::Array(arr)),
        ]);
        let mut txt = obj.to_json_string();
        txt.push('\n');
        let tmp = path.with_extension("json.tmp");
        let ok = std::fs::write(&tmp, txt.as_bytes()).is_ok()
            && std::fs::rename(&tmp, &path).is_ok();
        if ok {
            self.dirty = false;
            self.updates_since_save = 0;
            self.last_save = Some(std::time::Instant::now());
        }
        ok
    }

    fn maybe_save(&mut self) {
        if !self.dirty || self.calib_path.is_none() {
            return;
        }
        let due = self.updates_since_save >= 16
            || self
                .last_save
                .map_or(true, |t| t.elapsed().as_secs_f32() >= 1.0);
        if due {
            self.save_calibration();
        }
    }

    fn reset_backoff(&mut self) {
        self.consecutive_zero = 0;
        self.backoff_remaining = 0;
        self.backoff_next = 1;
    }

    /// Choose speculative draft length K in 0..=5.
    pub fn choose_k(&mut self, match_len: usize, available: usize, generated_tail: &[u32]) -> usize {
        self.stats.queries += 1;
        if repetition_loop_veto(generated_tail) {
            self.stats.skipped_repeat += 1;
            self.stats.k_hist[0] += 1;
            return 0;
        }
        if match_len < self.cfg.min_match_len || available == 0 {
            self.stats.skipped_low_match += 1;
            self.stats.k_hist[0] += 1;
            return 0;
        }
        if match_len >= 6 {
            // Strong suffix match: clear any backoff and probe immediately.
            self.reset_backoff();
        }
        if self.backoff_remaining > 0 {
            self.backoff_remaining -= 1;
            self.stats.skipped_low_ewma += 1;
            self.stats.k_hist[0] += 1;
            return 0;
        }
        let cap = cap_for_match(match_len).min(self.cfg.max_k).min(5);
        let limit = cap.min(available);
        if limit == 0 {
            self.stats.skipped_short_continuation += 1;
            self.stats.k_hist[0] += 1;
            return 0;
        }
        let base_rate = self.tok_per_ms[0];
        let mut best_k = 0usize;
        let mut best_rate = base_rate;
        for k in 1..=limit {
            let r = self.tok_per_ms[k];
            if r > best_rate {
                best_rate = r;
                best_k = k;
            }
        }
        if best_k == 0 {
            self.stats.k_hist[0] += 1;
            return 0;
        }
        self.stats.k_hist[best_k] += 1;
        best_k
    }

    /// Record a plain M=1 decode step (baseline K=0 observation).
    pub fn on_decode(&mut self, secs: f64) {
        let ms = (secs * 1000.0).max(0.001) as f32;
        let a = self.alpha;
        self.round_ms[0] = (1.0 - a) * self.round_ms[0] + a * ms;
        self.tok_per_ms[0] = (1.0 - a) * self.tok_per_ms[0] + a * (1.0 / ms);
        for k in 1..=5 {
            // Guesses follow the measured decode time, otherwise a model much
            // faster than the prior would never try to speculate. Measured
            // lengths drift back to the prior acceptance, so that one stretch
            // of rejected drafts does not rule them out for good.
            if !self.measured[k] {
                self.round_ms[k] = self.round_ms[0] * (1.0 + 0.06 * k as f32);
            }
            let prior = (1.0 + 0.75 * k as f32) / self.round_ms[k].max(0.001);
            let step = if self.measured[k] { 0.02 } else { 1.0 };
            self.tok_per_ms[k] += step * (prior - self.tok_per_ms[k]);
        }
        self.updates_since_save += 1;
        self.dirty = true;
        self.maybe_save();
    }

    /// Record one verify round with draft length `k`, `accepted` draft tokens
    /// and wall time `ms`.
    pub fn on_verify(&mut self, k: usize, accepted: usize, ms: f64) {
        if k == 0 || k > 5 {
            return;
        }
        let dur = ms.max(0.001) as f32;
        let acc = accepted.min(k);
        let emitted = 1.0 + acc as f32;
        let a = self.alpha;
        if !std::mem::replace(&mut self.measured[k], true) {
            // The first measurement replaces the guessed time.
            self.round_ms[k] = dur;
            self.tok_per_ms[k] = (1.0 + 0.75 * k as f32) / dur;
        }
        self.round_ms[k] = (1.0 - a) * self.round_ms[k] + a * dur;
        self.tok_per_ms[k] = (1.0 - a) * self.tok_per_ms[k] + a * (emitted / dur);
        self.stats.verifies += 1;
        self.stats.drafted += k as u64;
        self.stats.accepted += acc as u64;
        if acc > 0 {
            self.reset_backoff();
        } else {
            self.consecutive_zero += 1;
            if self.consecutive_zero >= 2 {
                self.backoff_remaining = self.backoff_next as u64;
                self.backoff_next = (self.backoff_next * 2).min(32);
                self.consecutive_zero = 0;
            }
        }
        self.updates_since_save += 1;
        self.dirty = true;
        self.maybe_save();
    }
}

impl Drop for SpecBandit {
    fn drop(&mut self) {
        if self.dirty && self.calib_path.is_some() {
            self.save_calibration();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn varlen_matcher_and_scheduler_ramp_to_k5() {
        let mut m = SuffixMatcher::new();
        let mut hist: Vec<u32> = vec![11, 12, 13, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        hist.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        let r = m.lookup(&hist, 5);
        assert_eq!(r.match_len, 8);
        assert_eq!(r.tokens, vec![9, 10, 1, 2, 3]);
        let mut s = ConfidenceScheduler::default();
        assert_eq!(s.choose_k(0, 0), 0);
        assert_eq!(s.choose_k(2, 5), 0);
        assert_eq!(s.choose_k(3, 5), 2);
        assert_eq!(s.choose_k(4, 5), 3);
        assert_eq!(s.choose_k(5, 5), 4);
        assert_eq!(s.choose_k(6, 5), 5);
        for _ in 0..40 {
            s.on_verify_result(5, 0);
        }
        assert_eq!(s.choose_k(8, 5), 0);
    }

    #[test]
    fn spec_bandit_caps_respect_match_len_and_available() {
        let mut b = SpecBandit::new(5);
        let tail = [10u32, 11, 12, 13, 14, 15];
        assert_eq!(b.choose_k(0, 5, &tail), 0);
        assert_eq!(b.choose_k(2, 5, &tail), 0);
        let k3 = b.choose_k(3, 5, &tail);
        assert!((1..=3).contains(&k3), "match_len=3 k={k3}");
        let k4 = b.choose_k(4, 5, &tail);
        assert!((1..=4).contains(&k4), "match_len=4 k={k4}");
        let k5 = b.choose_k(5, 5, &tail);
        assert!((1..=4).contains(&k5), "match_len=5 k={k5}");
        let k6 = b.choose_k(8, 5, &tail);
        assert!((1..=5).contains(&k6), "match_len=8 k={k6}");
        assert_eq!(b.choose_k(8, 2, &tail), 2);
        assert_eq!(b.choose_k(8, 0, &tail), 0);
    }

    #[test]
    fn spec_bandit_exponential_backoff_and_reset() {
        let mut b = SpecBandit::new(5);
        let tail = [1u32, 2, 3, 4, 5, 6];
        // Force a low-cost K=5 prior so the bandit wants to speculate.
        b.tok_per_ms[0] = 0.03;
        b.tok_per_ms[5] = 0.12;
        let mut gaps = Vec::new();
        // Probe rounds with medium (match_len=4) matches; observe 1,2,4,8,16,32
        // consecutive skipped choices in each exponential backoff stage.
        for cycle in 0..6u32 {
            let k = b.choose_k(4, 5, &tail);
            assert!(k > 0, "expected probe after backoff cycle {cycle}");
            b.on_verify(k, 0, 30.0);
            let k2 = b.choose_k(4, 5, &tail);
            assert!(k2 > 0, "expected second probe cycle {cycle}");
            b.on_verify(k2, 0, 30.0);
            let mut skipped = 0usize;
            loop {
                let kk = b.choose_k(4, 5, &tail);
                if kk == 0 {
                    skipped += 1;
                    if skipped > 40 {
                        break;
                    }
                } else {
                    break;
                }
            }
            gaps.push(skipped);
            assert_eq!(skipped, 1usize << cycle, "backoff cycle {cycle}");
        }
        // An accept resets backoff immediately.
        let mut b2 = SpecBandit::new(5);
        b2.tok_per_ms[0] = 0.03;
        b2.tok_per_ms[5] = 0.12;
        for _ in 0..2 {
            let k = b2.choose_k(4, 5, &tail);
            b2.on_verify(k.max(1), 0, 30.0);
        }
        assert_eq!(b2.choose_k(4, 5, &tail), 0);
        assert!(b2.choose_k(4, 5, &tail) > 0);
        let k = b2.choose_k(4, 5, &tail).max(1);
        b2.on_verify(k, k, 30.0);
        assert!(b2.choose_k(4, 5, &tail) > 0);
        // Strong match (>=6) clears backoff immediately.
        let mut b3 = SpecBandit::new(5);
        b3.tok_per_ms[0] = 0.03;
        b3.tok_per_ms[5] = 0.12;
        for _ in 0..2 {
            let k = b3.choose_k(4, 5, &tail);
            b3.on_verify(k.max(1), 0, 30.0);
        }
        assert_eq!(b3.choose_k(4, 5, &tail), 0);
        assert!(b3.choose_k(8, 5, &tail) > 0);
    }

    #[test]
    fn spec_bandit_explores_whatever_the_decode_speed() {
        for ms in [0.3, 8.0, 200.0] {
            let mut b = SpecBandit::new(5);
            for _ in 0..50 {
                b.on_decode(ms / 1e3);
            }
            assert_eq!(b.choose_k(8, 5, &[]), 5, "{ms} ms per token");
            // Rejected drafts turn it off, plain decoding lets it retry. At 1.3x
            // the decode time, the prior acceptance of length 5 has decayed
            // enough after 11 rejections.
            for k in (1..=5).cycle().take(5 * 12) {
                b.on_verify(k, 0, ms * 1.3);
            }
            assert_eq!(b.choose_k(8, 5, &[]), 0);
            for _ in 0..200 {
                b.on_decode(ms / 1e3);
            }
            assert!(b.choose_k(8, 5, &[]) > 0);
        }
    }

    #[test]
    fn spec_bandit_repetition_loop_veto() {
        assert!(repetition_loop_veto(&[1, 2, 3, 1, 2, 3, 1, 2, 3]));
        assert!(repetition_loop_veto(&[9, 7, 7, 7, 7]));
        assert!(repetition_loop_veto(&[0, 5, 4, 3, 5, 4, 3, 5, 4, 3]));
        assert!(!repetition_loop_veto(&[1, 2, 3, 4, 5, 6]));
        assert!(!repetition_loop_veto(&[1, 2, 1, 2, 3, 4]));
        let mut b = SpecBandit::new(5);
        assert_eq!(b.choose_k(8, 5, &[1, 2, 3, 1, 2, 3, 1, 2, 3]), 0);
        assert_eq!(b.stats.skipped_repeat, 1);
    }

    #[test]
    fn spec_bandit_calibration_persists_round_ms_json() {
        let mut p = std::env::temp_dir();
        p.push(format!("lnl_spec_calib_test_{}.json", std::process::id()));
        let _ = std::fs::remove_file(&p);
        let mut b = SpecBandit::new(5).with_calib_path(p.clone());
        b.round_ms = [12.5, 14.0, 15.5, 17.0, 18.5, 20.0];
        assert!(b.save_calibration());
        let txt = std::fs::read_to_string(&p).unwrap();
        assert!(txt.contains("\"round_ms\""));
        let mut b2 = SpecBandit::new(5).with_calib_path(p.clone());
        assert!(b2.load_calibration());
        for k in 0..=5 {
            assert!((b2.round_ms[k] - b.round_ms[k]).abs() < 1e-4, "k={k}");
        }
        assert!(b2.tok_per_ms[0] > 0.0);
        // Corrupted calibration is ignored gracefully.
        std::fs::write(&p, b"not json").unwrap();
        let mut b3 = SpecBandit::new(5).with_calib_path(p.clone());
        assert!(!b3.load_calibration());
        assert_eq!(b3.round_ms[0], 30.0);
        let _ = std::fs::remove_file(&p);
    }
}
