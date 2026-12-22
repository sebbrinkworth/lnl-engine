//! `npu_top`: live ANSI terminal view of a server's `/metrics`.

use std::collections::VecDeque;
use std::io::{IsTerminal, Read, Write};
use std::net::TcpStream;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use npu4_backend::Res;

use crate::metrics::{MetricsSnapshot, SlotMetrics};

const SPARK: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

pub const HUD_DEFAULT_WIDTH: usize = 104;

#[derive(Clone, Debug, Default)]
pub struct HudHistory {
    pub decode: VecDeque<f64>,
    pub prefill: VecDeque<f64>,
    pub accept: VecDeque<f64>,
    pub round_ms: VecDeque<f64>,
    pub rss: VecDeque<f64>,
}

impl HudHistory {
    pub fn push(&mut self, s: &MetricsSnapshot, cap: usize) {
        let cap = cap.max(8);
        let push = |q: &mut VecDeque<f64>, v: f64, cap: usize| {
            q.push_back(v);
            while q.len() > cap {
                q.pop_front();
            }
        };
        push(&mut self.decode, s.decode_tok_s, cap);
        push(&mut self.prefill, s.prefill_tok_s, cap);
        push(&mut self.accept, s.accept_len, cap);
        push(&mut self.round_ms, s.round_ms, cap);
        push(&mut self.rss, s.rss_mb / 1024.0, cap);
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn paint(s: &str, code: &str, color: bool) -> String {
    if color {
        format!("\x1b[{}m{}\x1b[0m", code, s)
    } else {
        s.to_string()
    }
}

fn truncate_chars(s: &str, max: usize) -> String {
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i >= max {
            break;
        }
        out.push(c);
    }
    out
}

fn pad_right(s: &str, width: usize) -> String {
    let n = s.chars().count();
    if n >= width {
        truncate_chars(s, width)
    } else {
        let mut out = s.to_string();
        for _ in n..width {
            out.push(' ');
        }
        out
    }
}

fn fmt_uptime(secs: f64) -> String {
    let s = secs.max(0.0) as u64;
    format!("{:02}:{:02}:{:02}", s / 3600, (s / 60) % 60, s % 60)
}

fn fmt_swap(bytes: u64) -> String {
    if bytes == 0 {
        "0 B".to_string()
    } else if bytes >= 1024 * 1024 * 1024 {
        format!("{:.2} GiB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
    } else if bytes >= 1024 * 1024 {
        format!("{:.1} MiB", bytes as f64 / (1024.0 * 1024.0))
    } else if bytes >= 1024 {
        format!("{:.1} KiB", bytes as f64 / 1024.0)
    } else {
        format!("{} B", bytes)
    }
}

fn gauge(value: f64, max: f64, width: usize) -> String {
    let w = width.max(4);
    let frac = if max > 0.0 {
        (value / max).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let filled = ((frac * w as f64).round() as usize).min(w);
    let mut s = String::new();
    for _ in 0..filled {
        s.push('█');
    }
    for _ in filled..w {
        s.push('░');
    }
    s
}

fn sparkline(vals: &[f64], width: usize) -> String {
    let w = width.max(1);
    let mut v: Vec<f64> = if vals.is_empty() { vec![0.0] } else { vals.to_vec() };
    if v.len() < w {
        let first = v[0];
        let mut padded = vec![first; w - v.len()];
        padded.extend_from_slice(&v);
        v = padded;
    } else if v.len() > w {
        v = v[v.len() - w..].to_vec();
    }
    let min = v.iter().cloned().fold(f64::INFINITY, f64::min);
    let max = v.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let span = max - min;
    let mut out = String::new();
    for &x in &v {
        let idx = if span <= 1e-9 {
            if x > 0.0 {
                4
            } else {
                0
            }
        } else {
            (((x - min) / span) * 7.0).round().clamp(0.0, 7.0) as usize
        };
        out.push(SPARK[idx]);
    }
    out
}

fn spark_single(value: f64, scale: f64) -> String {
    let v = if scale > 0.0 {
        (value / scale).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let idx = ((v * 7.0).round() as usize).min(7);
    SPARK[idx].to_string()
}

fn progress_bar(done: usize, total: usize, width: usize) -> String {
    let w = width.max(4);
    if total == 0 {
        return "░".repeat(w);
    }
    let frac = (done as f64 / total as f64).clamp(0.0, 1.0);
    let filled = ((frac * w as f64).round() as usize).min(w);
    let mut s = String::new();
    for _ in 0..filled {
        s.push('█');
    }
    for _ in filled..w {
        s.push('░');
    }
    s
}

fn base_name(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

/// Render one complete HUD frame from a metrics snapshot.
pub fn render_hud(
    snapshot: &MetricsSnapshot,
    history: &HudHistory,
    width: usize,
    color: bool,
) -> String {
    let width = width.clamp(88, 118);
    let inner = width - 4;
    let mut lines: Vec<(String, Option<&'static str>)> = Vec::new();

    let phase = snapshot.phase.to_ascii_lowercase();
    let phase_upper = match phase.as_str() {
        "prefill" => "PREFILL",
        "decode" => "DECODE",
        _ => "IDLE",
    };
    let swap_txt = fmt_swap(snapshot.swap_bytes);
    let swap_tag = if snapshot.swap_bytes == 0 {
        format!("{} SWAP", swap_txt)
    } else {
        format!("{} SWAP!", swap_txt)
    };
    let pack = if snapshot.pack.is_empty() {
        "pack=?".to_string()
    } else {
        format!("pack={}", base_name(&snapshot.pack))
    };
    let spec = match (snapshot.tree_nodes, snapshot.drafter.as_str()) {
        (0 | 1, _) => "Speculation off".to_string(),
        (n, "") => format!("Lookup drafts · {n} nodes"),
        (n, name) => format!("{name} drafts · {n} nodes"),
    };

    lines.push((
        format!(
            "lnl-engine · {} · {}",
            snapshot.model, snapshot.backend
        ),
        Some("1;36"),
    ));
    lines.push((
        format!(
            "{} · {} · {} cached tokens",
            swap_tag,
            pack,
            snapshot.cached_tokens
        ),
        Some("2"),
    ));
    lines.push((
        format!(
            "{} · Uptime {} · Req {} · Hit/miss {}/{}",
            spec,
            fmt_uptime(snapshot.uptime_s),
            snapshot.total_requests,
            snapshot.cache_hits,
            snapshot.cache_misses
        ),
        Some("2"),
    ));
    lines.push((
        format!(
            "Disk cache {} hits · {:.0} MB · Vision {:.1} ms",
            snapshot.disk_hits, snapshot.disk_mb, snapshot.vision_ms
        ),
        Some("2"),
    ));

    // Phase + prefill progress.
    let pct = if snapshot.prefill_total > 0 {
        (snapshot.prefill_done as f64 / snapshot.prefill_total as f64 * 100.0).clamp(0.0, 100.0)
    } else {
        0.0
    };
    lines.push((
        format!(
            "Phase {:<7} · Prefill {:>3.0}% [{:>6}/{:<6}] {} · Active slot {}",
            phase_upper,
            pct,
            snapshot.prefill_done,
            snapshot.prefill_total,
            progress_bar(snapshot.prefill_done, snapshot.prefill_total, 24),
            snapshot
                .active_slot
                .map(|s| format!("#{}", s))
                .unwrap_or_else(|| "--".to_string())
        ),
        Some(match phase.as_str() {
            "decode" => "1;32",
            "prefill" => "1;33",
            _ => "1;34",
        }),
    ));

    lines.push((
        format!(
            "Throughput   decode {:>6.2} tok/s  prefill {:>7.1} tok/s  accept {:.2} tok  round {:.1} ms",
            snapshot.decode_tok_s,
            snapshot.prefill_tok_s,
            snapshot.accept_len,
            snapshot.round_ms
        ),
        None,
    ));

    let bars = [
        ("Decode  ", snapshot.decode_tok_s, 80.0, &history.decode, "tok/s"),
        ("Prefill ", snapshot.prefill_tok_s, 2400.0, &history.prefill, "tok/s"),
        ("Accept  ", snapshot.accept_len, 16.0, &history.accept, "tok"),
        ("Round ms", snapshot.round_ms, 120.0, &history.round_ms, "ms"),
        ("RSS GiB ", snapshot.rss_mb / 1024.0, 16.0, &history.rss, "GiB"),
    ];
    for (label, value, scale, hist, unit) in bars.iter() {
        let spark = if hist.is_empty() {
            spark_single(*value, *scale).repeat(24)
        } else {
            sparkline(&hist.iter().copied().collect::<Vec<_>>(), 24)
        };
        lines.push((
            format!(
                "  {} {} {} {:>6.2} {}",
                label,
                gauge(*value, *scale, 22),
                spark,
                value,
                unit
            ),
            None,
        ));
    }
    lines.push((
        format!(
            "  RSS {:.0} MB (peak {:.0} MB) · Swap {} (mandatory 0 B)",
            snapshot.rss_mb, snapshot.peak_rss_mb, swap_txt
        ),
        None,
    ));
    lines.push((
        format!(
            "  Tokens prompt {} · completion {} · requests {}",
            snapshot.total_prompt_tokens, snapshot.total_completion_tokens, snapshot.total_requests
        ),
        None,
    ));

    // Where a decode pass spends its time.
    let comps: [(&str, f64, char); 3] = [
        ("NPU", snapshot.npu_ms.max(0.0), '█'),
        ("CPU", snapshot.cpu_ms.max(0.0), '▓'),
        ("Draft", snapshot.draft_ms.max(0.0), '▒'),
    ];
    let sum: f64 = comps.iter().map(|c| c.1).sum();
    let bar_w = inner.min(84);
    let mut pipe_bar = String::new();
    if sum > 0.0 {
        let mut used = 0usize;
        for (ci, (_, v, ch)) in comps.iter().enumerate() {
            let w = if ci == comps.len() - 1 {
                bar_w.saturating_sub(used)
            } else {
                ((v / sum) * bar_w as f64).round() as usize
            };
            let w = w.min(bar_w.saturating_sub(used));
            for _ in 0..w {
                pipe_bar.push(*ch);
            }
            used += w;
        }
        while pipe_bar.chars().count() < bar_w {
            pipe_bar.push(' ');
        }
    } else {
        pipe_bar = "░".repeat(bar_w);
    }
    let pct_of = |v: f64| -> f64 {
        if sum > 0.0 {
            v / sum * 100.0
        } else {
            0.0
        }
    };
    lines.push((format!("Decode pass · {:.2} ms", snapshot.round_ms), Some("1;36")));
    lines.push((pipe_bar, None));
    let shares: Vec<String> =
        comps.iter().map(|(name, v, _)| format!("{name} {v:5.2}ms {:4.1}%", pct_of(*v))).collect();
    lines.push((shares.join(" │ "), None));

    // Power/thermal badge.
    let power_state = if snapshot.power_state.is_empty() {
        "ac"
    } else {
        snapshot.power_state.as_str()
    };
    let wait_txt = if snapshot.low_cpu_wait {
        "low-CPU IRQ BO_WAIT"
    } else {
        "turbo spin"
    };
    lines.push((
        format!(
            "Power {} · {:.1}°C · {} · drafts accepted {} in {} rounds",
            power_state.to_ascii_uppercase(),
            snapshot.temp_c,
            wait_txt,
            snapshot.spec_accepted,
            snapshot.spec_rounds
        ),
        Some(match power_state {
            "battery" => "1;33",
            "thermal" => "1;31",
            _ => "1;32",
        }),
    ));

    // Prefix cache slots table.
    lines.push((
        "Prefix cache".to_string(),
        Some("1;33"),
    ));
    lines.push((
        format!(
            "{:<14} {:>7} {:>9} {:>6} {:>6} {:>10}",
            "Slot", "Tokens", "State MB", "Hits", "Evict", "Last used"
        ),
        Some("2"),
    ));
    let now = now_ms();
    let rows = snapshot.slots.len().max(4);
    for i in 0..rows {
        let line = match snapshot.slots.iter().find(|x| x.id == i).or_else(|| snapshot.slots.get(i)) {
            Some(sl) if sl.tokens > 0 => {
                let used = if sl.last_used_ms > 0 {
                    let age = now.saturating_sub(sl.last_used_ms);
                    format!("{:.1}s ago", age as f64 / 1000.0)
                } else {
                    "--".to_string()
                };
                let state = if snapshot.active_slot == Some(sl.id) {
                    format!("#{:<5} ACTIVE", sl.id)
                } else {
                    format!("#{:<5}", sl.id)
                };
                format!(
                    "{:<14} {:>7} {:>9.1} {:>6} {:>6} {:>10}",
                    state, sl.tokens, sl.state_mb, sl.hits, sl.evictions, used
                )
            }
            _ => format!(
                "{:<14} {:>7} {:>9} {:>6} {:>6} {:>10}",
                format!("#{:<5}", i),
                0,
                "0.0",
                0,
                0,
                "--"
            ),
        };
        lines.push((line, None));
    }

    let preview = snapshot.last_preview.trim();
    if !preview.is_empty() {
        lines.push((format!("Preview: {}", preview), Some("3")));
    }

    // Frame assembly.
    let border = "─".repeat(width - 2);
    let mut out = String::new();
    out.push_str(&paint(&format!("┌{}┐", border), "36", color));
    out.push('\n');
    for (text, code) in lines.iter() {
        let body = pad_right(text, inner);
        let left = paint("│", "36", color);
        let right = paint("│", "36", color);
        let content = match code {
            Some(c) if color => paint(&body, c, true),
            _ => body,
        };
        out.push_str(&left);
        out.push(' ');
        out.push_str(&content);
        out.push(' ');
        out.push_str(&right);
        out.push('\n');
    }
    out.push_str(&paint(&format!("└{}┘", "─".repeat(width - 2)), "36", color));
    if color {
        out.push_str("\x1b[0m");
    }
    out
}

/// Offline synthetic snapshot for `npu_top --demo` and unit tests.
pub fn demo_snapshot() -> MetricsSnapshot {
    let now = now_ms();
    let slot = |id, tokens, hits, state_mb, age| SlotMetrics { id, tokens, hits, evictions: 0, state_mb, last_used_ms: now - age };
    MetricsSnapshot {
        model: "demo-2b".into(),
        backend: "NPU4 DPU (/dev/accel/accel0)".into(),
        pack: "weights/demo-2b-i4.nnpu".into(),
        drafter: "DFlash2".into(),
        tree_nodes: 15,
        phase: "decode".into(),
        uptime_s: 1875.0,
        decode_tok_s: 50.0,
        prefill_tok_s: 2000.0,
        accept_len: 4.25,
        round_ms: 85.0,
        npu_ms: 54.0,
        cpu_ms: 10.5,
        draft_ms: 20.0,
        vision_ms: 0.0,
        rss_mb: 612.4,
        peak_rss_mb: 688.0,
        swap_bytes: 0,
        total_requests: 7,
        total_prompt_tokens: 15320,
        total_completion_tokens: 4312,
        cache_hits: 5,
        cache_misses: 2,
        disk_hits: 1,
        disk_mb: 310.0,
        cached_tokens: 12480,
        prefill_done: 512,
        prefill_total: 512,
        active_slot: Some(1),
        last_preview: "synthetic demo values".into(),
        spec_rounds: 290,
        spec_accepted: 942,
        grammar_masked_steps: 3,
        power_state: "ac".into(),
        temp_c: 54.0,
        low_cpu_wait: false,
        slots: vec![slot(0, 4096, 4, 27.0, 1200), slot(1, 488, 1, 3.2, 300)],
    }
}

/// Fetch `/metrics` from the server using a minimal HTTP/1.1 client.
pub fn fetch_metrics(url: &str) -> Res<MetricsSnapshot> {
    let rest = url.strip_prefix("http://").unwrap_or(url);
    let (hostport, path) = match rest.find('/') {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, "/metrics"),
    };
    let addr = if hostport.contains(':') {
        hostport.to_string()
    } else {
        format!("{}:80", hostport)
    };
    let mut stream = TcpStream::connect(&addr).map_err(|e| format!("connect {addr}: {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(3)));
    let req = format!(
        "GET {} HTTP/1.1\r\nHost: {}\r\nAccept: application/json\r\nConnection: close\r\n\r\n",
        path, hostport
    );
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("write: {e}"))?;
    let mut resp = Vec::new();
    let mut tmp = [0u8; 8192];
    loop {
        match stream.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => {
                resp.extend_from_slice(&tmp[..n]);
                if resp.len() > 16 * 1024 * 1024 {
                    return Err("response too large".into());
                }
            }
            Err(e) => return Err(format!("read: {e}")),
        }
    }
    let pos = resp
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| "malformed HTTP response".to_string())?;
    let body = &resp[pos + 4..];
    let text = std::str::from_utf8(body).map_err(|_| "non-UTF-8 response".to_string())?;
    MetricsSnapshot::from_json_str(text).ok_or_else(|| "unexpected metrics JSON".to_string())
}

pub const TOP_USAGE: &str = "[--url URL] [--interval-ms N] [--snapshot] [--demo] [--width N]";

/// Run the terminal view until interrupted, or once with `--snapshot`.
pub fn run_cli(args: impl Iterator<Item = String>) -> Res<()> {
    let mut url = "http://127.0.0.1:8080/metrics".to_string();
    let (mut interval, mut width) = (150, HUD_DEFAULT_WIDTH);
    let (mut once, mut demo) = (false, false);
    let mut args = args;
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("missing value for {arg}"));
        let number = |v: String| v.parse().map_err(|_| format!("bad number {v:?}"));
        match arg.as_str() {
            "--url" => url = value()?,
            "--interval-ms" => interval = number(value()?)?,
            "--width" => width = number(value()?)?,
            "--snapshot" => once = true,
            "--demo" => demo = true,
            "-h" | "--help" => {
                println!("usage: lnl top {TOP_USAGE}");
                return Ok(());
            }
            _ => return Err(format!("unknown argument {arg}; usage: {TOP_USAGE}")),
        }
    }
    let fetch = || if demo { Ok(demo_snapshot()) } else { fetch_metrics(&url) };
    let mut history = HudHistory::default();
    if once {
        let snapshot = fetch()?;
        history.push(&snapshot, 24);
        println!("{}", render_hud(&snapshot, &history, width, false));
        return Ok(());
    }
    let color = std::io::stdout().is_terminal();
    loop {
        let frame = match fetch() {
            Ok(snapshot) => {
                history.push(&snapshot, 48);
                render_hud(&snapshot, &history, width, color)
            }
            Err(e) => format!("npu_top: {e} ({url})"),
        };
        let mut out = std::io::stdout();
        // A closed pipe ends the program.
        write!(out, "\x1b[2J\x1b[H{frame}\n").and_then(|()| out.flush()).map_err(|e| e.to_string())?;
        std::thread::sleep(Duration::from_millis(interval as u64));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hud_snapshot_renders_all_sections() {
        let snap = demo_snapshot();
        let mut hist = HudHistory::default();
        hist.push(&snap, 16);
        let frame = render_hud(&snap, &hist, 104, false);
        for needle in [
            "lnl-engine",
            "demo-2b",
            "/dev/accel/accel0",
            "0 B SWAP",
            "demo-2b-i4.nnpu",
            "DFlash2 drafts · 15 nodes",
            "DECODE",
            "decode",
            "prefill",
            "accept",
            "round",
            "Decode pass",
            "NPU 54.00ms",
            "CPU 10.50ms",
            "Draft 20.00ms",
            "Vision",
            "Prefix cache",
            "Preview: synthetic demo values",
        ] {
            assert!(frame.contains(needle), "missing {needle:?} in HUD frame\n{frame}");
        }
        assert!(frame.contains('┌') && frame.contains('┘'));
        assert!(!frame.contains('\x1b'));
        for width in [88, 104, 118] {
            let frame = render_hud(&snap, &hist, width, false);
            assert!(frame.lines().all(|l| l.chars().count() == width), "{frame}");
        }
        assert!(render_hud(&snap, &hist, 104, true).contains("\x1b["));
    }

    #[test]
    fn hud_handles_an_empty_snapshot() {
        let frame = render_hud(&MetricsSnapshot::default(), &HudHistory::default(), 0, false);
        assert!(frame.contains("IDLE") && frame.contains("Speculation off"));
    }
}
