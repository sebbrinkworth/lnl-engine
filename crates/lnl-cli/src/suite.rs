//! `--suite` and `--trace`: greedy decoding of fixed prompts, timed per round.
//!
//! Speculation must not change the output, so the suite decodes every prompt
//! twice and compares all tokens. Two rates are reported: `tok_s` counts the
//! tokens after the first over the time of the rounds; `tok_s_all` is the
//! definition of an earlier engine, all tokens over the rounds plus the
//! drafter's share of the prefill.
//!
//! In the log, `ms` is the work of a round, `wall_ms` the time from the end of
//! the round before (or from the first token) to its own end, and `t_ms` the
//! clock at its end, zero at the first token. Trees have `tree_nodes` rows: the
//! root, which is the last token decoded, and `tree_nodes - 1` drafted ones.

use std::fmt::Write as _;
use std::fs::{File, OpenOptions};
use std::io::Write as _;
use std::path::Path;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use npu4_backend::chat::{ChatMessage, ChatOptions};
use npu4_backend::runtime::{DraftStats, ForwardInput, ModelRuntime, RunStats};
use npu4_backend::{ChatFormatter, Res, TokenCodec};
use npu4_core::drm::{bo_wait_stats, spin_us, LOW_CPU_WAIT};
use npu4_core::json::{self, json_escape};
use npu4_core::power::{Conditions, PowerMode, PowerMonitor, PowerStatus, Sampler};
use npu4_core::prof::{self, Event, Usage};
use npu4_cpu::logits::argmax_f32;
use npu4_cpu::pool::enter_decode_spin;

use crate::args::Args;
use crate::models;

const PROMPTS: [(&str, &str); 8] = [
    ("code_rust", "struct Point { x: f64, y: f64 }\n\nimpl Point {\n    fn distance(&self) -> f64 {\n        (self.x * self.x + self.y * self.y).sqrt()\n    }\n}\n\n"),
    ("factual_qa", "The Sun is the star at the center of the solar system. It is a nearly perfect ball of hot plasma that provides light and heat to the planets. The Earth orbits the Sun once every"),
    ("json_struct", "{\"a\": 1, \"b\": 2, \"c\": 3, \"d\": 4, \"e\": 5, \"f\": "),
    ("creative_prose", "The train arrived at the station just as the rain began to fall. People opened their umbrellas and hurried across the platform toward the warm lights of the waiting room. A few"),
    ("code_python", "def factorial(n):\n    result = 1\n    for i in range(1, n + 1):\n        result *= i\n    return result\n\nprint(factorial(5))\n"),
    ("factual_tech", "A solid state drive stores data in flash memory with no moving parts. It is faster and quieter than a hard disk drive and uses less power, but it has a limited number of write cycles."),
    ("xml_toolcall", "<root>\n  <item id=\"1\">one</item>\n  <item id=\"2\">two</item>\n  <item id=\"3\">"),
    ("markdown_doc", "# Welcome\n\nThank you for using this application. This document will help you get started and answer common questions.\n\n## Getting Started\n\nFirst, open the application from the menu. Then select a file or create a new one.\n\n"),
];
const PROMPT_TOKENS: usize = 256;

/// Questions after the first 4096 or 16384 tokens of the corpus.
const TASKS: [(&str, &str); 2] = [
    ("summary", "\n\nQuestion: What is the document above about? Give a detailed summary of its main sections and findings."),
    ("quote", "\n\nQuestion: Quote the exact first sentence near the beginning of the document above about the target model and its parameter count."),
];
const TASK_LENGTHS: [usize; 2] = [4096, 16384];
const TASK_TOKENS: usize = 128;

struct Case {
    name: String,
    group: &'static str,
    prompt: Vec<u32>,
    limit: usize,
}

/// One pass of plain decoding or one draft, verify, commit round.
#[derive(Default)]
struct Round {
    ms: f64,
    wall_ms: f64,
    t_ms: f64,
    /// Tokens in the context before it.
    pos: usize,
    /// Without the drafter's conditioning on the new tokens.
    commit_ms: f64,
    /// Tokens this round added to the output.
    tokens: Vec<u32>,
    nodes: usize,
    run: RunStats,
    draft: DraftStats,
    events: Vec<Event>,
    /// NPU waits that ended while polling, and in the kernel.
    waits: (u64, u64),
    main: Usage,
    process: Usage,
    /// Best two tokens and their scores, of a plain pass.
    top: Option<[(u32, f32); 2]>,
}

/// Best two of a row of logits.
fn top_two(logits: &[f32]) -> [(u32, f32); 2] {
    let mut top = [(0, f32::NEG_INFINITY); 2];
    for (i, &v) in logits.iter().enumerate() {
        if v > top[0].1 {
            top = [(i as u32, v), top[0]];
        } else if v > top[1].1 {
            top[1] = (i as u32, v);
        }
    }
    top
}

#[derive(Default)]
struct Decoded {
    tokens: Vec<u32>,
    prefill_ms: f64,
    /// Drafter's share of the prefill.
    init_ms: f64,
    rounds: Vec<Round>,
    first_top: [(u32, f32); 2],
    conditions: Conditions,
    power: PowerStatus,
    /// Whether NPU waits were cut short to save power.
    slow_wait: bool,
    /// Per thread, over all rounds.
    threads: Vec<(String, Usage)>,
}

impl Decoded {
    fn rounds_ms(&self) -> f64 {
        self.rounds.iter().map(|r| r.ms).sum()
    }

    fn all_ms(&self) -> f64 {
        self.init_ms + self.rounds_ms()
    }
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

/// Value at quantile `q` of ascending `v`, rounding the rank up.
fn quantile(v: &[f64], q: f64) -> f64 {
    v.get(((v.len().max(1) - 1) as f64 * q).ceil() as usize).copied().unwrap_or(0.0)
}

fn sorted(mut v: Vec<f64>) -> Vec<f64> {
    v.sort_by(f64::total_cmp);
    v
}

/// Greedy continuation of `prompt`; `nodes >= 2` speculates with the drafter.
fn decode(rt: &mut dyn ModelRuntime, prompt: &[u32], limit: usize, nodes: usize) -> Res<Decoded> {
    rt.reset();
    rt.take_draft_stats();
    let eos = rt.config().eos.clone();
    let t = Instant::now();
    let logits = rt.forward(ForwardInput::tokens(prompt))?.logits;
    let first = argmax_f32(&logits);
    let mut out = Decoded { tokens: vec![first], prefill_ms: ms(t), first_top: top_two(&logits), ..Decoded::default() };
    // Taken in any case, or the first round would be credited with it.
    let init_ms = rt.take_draft_stats().context_ms;
    out.init_ms = if nodes >= 2 { init_ms } else { 0.0 };
    let mut next = first;
    let sampler = Sampler::start(Duration::from_millis(200));
    let threads = Usage::threads();
    prof::record(true);
    let start = Instant::now();
    let (mut end_ms, mut main, mut process, mut waits) = (0.0, Usage::thread(), Usage::process(), bo_wait_stats());
    while out.tokens.len() < limit && !eos.contains(&next) {
        let t = Instant::now();
        // The device is busy most of the round: do not let workers park between
        // drafting and verification.
        let _spin = enter_decode_spin();
        let mut round = Round { nodes: 1, pos: rt.tokens().len(), ..Round::default() };
        let mut logits = None;
        let mut produced = Vec::new();
        if nodes >= 2 {
            let tree = rt.draft(next, nodes)?.ok_or("the drafter made no proposal")?;
            let verdict = rt.verify_tree(&tree)?;
            let path = tree.accept_greedy(&verdict.argmax);
            let c = Instant::now();
            rt.commit_tree(&path)?;
            round.commit_ms = ms(c);
            round.nodes = tree.len();
            round.run = verdict.stats;
            produced.extend(path.iter().map(|&n| verdict.argmax[n]));
        } else {
            let step = rt.forward(ForwardInput::tokens(&[next]))?;
            round.run = step.stats;
            produced.push(argmax_f32(&step.logits));
            logits = Some(step.logits);
        }
        round.ms = ms(t);
        round.draft = rt.take_draft_stats();
        if nodes < 2 {
            // Plain decoding would not feed a drafter.
            round.ms -= std::mem::take(&mut round.draft).context_ms;
        }
        round.commit_ms -= round.draft.context_ms;
        round.t_ms = ms(start);
        round.wall_ms = round.t_ms - std::mem::replace(&mut end_ms, round.t_ms);
        if round.ms <= 0.0 {
            return Err(format!("round {} took {} ms", out.rounds.len(), round.ms));
        }
        let end = produced.iter().position(|t| eos.contains(t)).map_or(produced.len(), |i| i + 1);
        produced.truncate(end.min(limit - out.tokens.len()));
        next = produced[produced.len() - 1];
        out.tokens.extend_from_slice(&produced);
        round.tokens = produced;
        round.top = logits.map(|l| top_two(&l));
        round.events = prof::take();
        let (m, p, w) = (Usage::thread(), Usage::process(), bo_wait_stats());
        round.main = m.since(std::mem::replace(&mut main, m));
        round.process = p.since(std::mem::replace(&mut process, p));
        round.waits = (w.0 - waits.0, w.1 - waits.1);
        waits = w;
        out.rounds.push(round);
    }
    prof::record(false);
    out.conditions = sampler.stop();
    out.power = PowerMonitor::new(PowerMode::Auto).observe();
    out.slow_wait = LOW_CPU_WAIT.load(Ordering::Relaxed);
    let before = |name: &str| threads.iter().find(|t| t.0 == name).map_or(Usage::default(), |t| t.1);
    out.threads = Usage::threads().into_iter().map(|(name, u)| { let b = before(&name); (name, u.since(b)) }).collect();
    Ok(out)
}

fn cases(args: &Args, codec: &dyn TokenCodec, chat: &dyn ChatFormatter, bos: u32) -> Res<Vec<Case>> {
    let encode = |text: &str| std::iter::once(bos).chain(codec.encode(text)).collect::<Vec<u32>>();
    let mut cases: Vec<Case> = PROMPTS
        .iter()
        .map(|&(name, text)| Case { name: name.into(), group: "prompts", prompt: encode(text), limit: PROMPT_TOKENS })
        .collect();
    if let Some(path) = &args.measure.corpus {
        let doc = encode(&read(path)?);
        for n in TASK_LENGTHS.into_iter().filter(|n| n + 512 <= args.ctx) {
            let doc = doc.get(..n).ok_or_else(|| format!("the corpus has only {} of {n} tokens", doc.len()))?;
            for (task, question) in TASKS {
                let prompt = doc.iter().copied().chain(codec.encode(question)).collect();
                cases.push(Case { name: format!("{n}_{task}"), group: "corpus", prompt, limit: TASK_TOKENS });
            }
        }
    }
    if let Some(path) = &args.measure.prompts {
        cases.retain(|c| c.group != "prompts");
        let options = ChatOptions { enable_thinking: args.server.thinking, ..ChatOptions::default() };
        for (i, text) in read(path)?.lines().filter(|l| !l.trim().is_empty()).enumerate() {
            let prompt = codec.encode(&chat.render(&[ChatMessage::new("user", text)], &[], options)?);
            cases.push(Case { name: format!("message_{i:02}"), group: "messages", prompt, limit: args.max_tokens });
        }
    }
    let wanted = &args.measure.cases;
    cases.retain(|c| wanted.is_empty() || wanted.iter().any(|w| c.name.contains(w.as_str())));
    if cases.is_empty() {
        return Err("--cases matches nothing".into());
    }
    Ok(cases)
}

fn read(path: &Path) -> Res<String> {
    std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))
}

/// Peak resident and swapped-out KiB of this process.
fn memory() -> (u64, u64) {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let field = |name: &str| {
        let line = status.lines().find(|l| l.starts_with(name))?;
        line.split_whitespace().nth(1)?.parse().ok()
    };
    (field("VmHWM:").unwrap_or(0), field("VmSwap:").unwrap_or(0))
}

fn list<T: ToString>(v: impl IntoIterator<Item = T>) -> String {
    format!("[{}]", v.into_iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","))
}

/// JSON lines, if asked for.
struct Log(Option<File>);

impl Log {
    fn open(args: &Args) -> Res<Self> {
        let open = |p: &Path| {
            let file = OpenOptions::new().create(true).append(true).open(p);
            file.map_err(|e| format!("open {}: {e}", p.display()))
        };
        args.measure.json.as_deref().map(open).transpose().map(Self)
    }

    fn line(&mut self, fields: &str) -> Res<()> {
        match &mut self.0 {
            Some(f) => writeln!(f, "{{{fields}}}").map_err(|e| format!("write log: {e}")),
            None => Ok(()),
        }
    }
}

fn breakdown(r: &RunStats, d: &DraftStats) -> String {
    let mut s = String::new();
    for (name, v) in [
        ("target_npu", r.npu_ms),
        ("target_attn", r.attn_ms),
        ("target_cpu", r.embed_ms + r.conv_ms + r.norm_ms + r.mlp_ms),
        ("head_npu", r.head_npu_ms),
        ("head_cpu", r.head_cpu_ms),
        ("target_total", r.total_ms),
        ("draft_npu", d.npu_ms),
        ("draft_attn", d.attn_ms),
        ("draft_head_npu", d.head_npu_ms),
        ("draft_head_cpu", d.head_cpu_ms),
        ("draft_select", d.select_ms),
        ("draft_total", d.draft_ms),
        ("context_npu", d.context_npu_ms),
        ("context_total", d.context_ms),
    ] {
        write!(s, ",\"{name}_ms\":{v:.3}").unwrap();
    }
    s
}

fn usage_fields(u: &Usage) -> String {
    format!(
        "{{\"minor_faults\":{},\"major_faults\":{},\"voluntary\":{},\"involuntary\":{}}}",
        u.minor_faults, u.major_faults, u.voluntary_switches, u.involuntary_switches
    )
}

/// Durations of the events of one kind, in order.
fn durations(events: &[Event], kind: &str) -> String {
    list(events.iter().filter(|e| e.kind == kind).map(|e| format!("{:.3}", e.ms)))
}

fn round_fields(r: &Round) -> String {
    let mut s = format!(
        "\"ms\":{:.3},\"wall_ms\":{:.3},\"pos\":{},\"nodes\":{},\"tokens\":{},\"commit_ms\":{:.3}{}",
        r.ms,
        r.wall_ms,
        r.pos,
        r.nodes,
        list(&r.tokens),
        r.commit_ms,
        breakdown(&r.run, &r.draft)
    );
    for kind in ["attn", "block", "draft_attn", "draft_block"] {
        write!(s, ",\"{kind}_each_ms\":{}", durations(&r.events, kind)).unwrap();
    }
    let jobs = r.events.iter().filter(|e| matches!(e.kind, "block" | "stage" | "draft_block"));
    if let Some(e) = jobs.max_by(|a, b| a.ms.total_cmp(&b.ms)) {
        write!(s, ",\"slowest_job\":{{\"kind\":\"{}\",\"id\":{},\"ms\":{:.3}}}", e.kind, e.id, e.ms).unwrap();
    }
    write!(
        s,
        ",\"builds_ms\":{},\"npu_waits\":{{\"polled\":{},\"kernel\":{}}},\"main_thread\":{},\"process\":{}",
        durations(&r.events, "build"),
        r.waits.0,
        r.waits.1,
        usage_fields(&r.main),
        usage_fields(&r.process)
    )
    .unwrap();
    if let Some([a, b]) = r.top {
        write!(s, ",\"top\":[{},{},{},{}]", a.0, a.1, b.0, b.1).unwrap();
    }
    s
}

/// The machine while a prompt was decoded.
fn condition_fields(d: &Decoded) -> String {
    let c = &d.conditions;
    let threads: Vec<_> = d.threads.iter().map(|(name, u)| format!("{}:{}", json_escape(name), usage_fields(u))).collect();
    format!(
        "\"power\":\"{}\",\"slow_wait\":{},\"npu_mhz\":{:.0},\"npu_mhz_max\":{:.0},\"cpu_mhz\":{:.0},\"temp_c\":{:.1},\"temp_c_max\":{:.1},\
         \"package_w\":{},\"throttled\":{},\"samples\":{},\"threads\":{{{}}}",
        d.power.state_str(),
        d.slow_wait,
        c.npu_mhz_mean,
        c.npu_mhz_max,
        c.cpu_mhz_mean,
        c.temp_c_mean,
        c.temp_c_max,
        c.package_w.map_or("null".into(), |w| format!("{w:.2}")),
        c.throttled,
        c.samples,
        threads.join(",")
    )
}

/// What was measured, and how.
fn setup_fields(args: &Args, nodes: usize) -> String {
    let file = |p: &Path| json_escape(&p.file_name().unwrap_or_default().to_string_lossy());
    let option = |p: &Option<std::path::PathBuf>| p.as_deref().map_or("null".into(), file);
    let plugin = args.plugin.map_or(String::new(), |p| format!(",{}:{}", json_escape(p.name), json_escape(p.version)));
    let knobs = std::env::vars().filter(|(k, _)| k.starts_with("LNL_") || k.starts_with("ZEOLITE_"));
    let knobs: Vec<_> = knobs.map(|(k, v)| format!("{}:{}", json_escape(&k), json_escape(&v))).collect();
    format!(
        "\"model\":\"{}\",\"weights\":{},\"draft\":{},\"draft_head\":{},\"git_shas\":{{\"lnl-engine\":\"{}\"{plugin}}},\"tree_nodes\":{nodes},\
         \"drafted_per_tree\":{},\"spin_us\":{},\"env\":{{{}}},\"package_w_note\":{}",
        args.model,
        file(&args.weights),
        option(&args.draft),
        option(&args.draft_head),
        env!("LNL_GIT_SHA"),
        nodes.saturating_sub(1),
        spin_us(),
        knobs.join(","),
        json_escape("null if RAPL's energy_uj is readable by root only")
    )
}

/// Plain tokens of an earlier log, by case.
fn plain_log(path: &Path) -> Res<Vec<(String, Vec<u32>)>> {
    let mut out = Vec::new();
    for line in read(path)?.lines() {
        let v = json::parse_str(line)?;
        let text = |k: &str| v.get(k).and_then(|x| x.as_str()).unwrap_or_default().to_string();
        if text("type") == "case" && text("mode") == "plain" {
            let ids = v.get("tokens").and_then(|t| t.as_arr()).ok_or("a case without tokens")?;
            out.push((text("case"), ids.iter().filter_map(|t| t.as_i64()).map(|t| t as u32).collect()));
        }
    }
    Ok(out)
}

/// Sums over the cases of one group and mode.
#[derive(Default)]
struct Total {
    cases: usize,
    tokens: usize,
    rounds_ms: f64,
    all_ms: f64,
    rate_sum: f64,
    rate_all_sum: f64,
    rounds: Vec<f64>,
    run: RunStats,
    draft: DraftStats,
    commit_ms: f64,
}

pub fn run(args: &Args) -> Res<()> {
    let mut rt = models::load(args, args.backend)?;
    let rt = &mut *rt;
    let (codec, chat) = models::text(args, rt.config().vocab)?;
    let nodes = if args.draft.is_some() { args.tree_nodes.min(rt.max_tree_nodes()) } else { 0 };
    let known = args.measure.plain.as_deref().map(plain_log).transpose()?.unwrap_or_default();
    let mut log = Log::open(args)?;
    log.line(&format!("\"type\":\"run\",{}", setup_fields(args, nodes)))?;
    let modes: &[(&str, usize)] = if nodes >= 2 { &[("plain", 0), ("spec", nodes)] } else { &[("plain", 0)] };
    let mut totals: Vec<(&str, &str, Total)> = Vec::new();
    let mut different = 0;
    let mut machine = Vec::new();
    for case in cases(args, &*codec, &*chat, rt.config().bos)? {
        let mut plain = known.iter().find(|k| k.0 == case.name).map(|k| k.1.clone());
        for &(mode, nodes) in modes {
            if mode == "plain" && plain.is_some() {
                continue;
            }
            let d = decode(rt, &case.prompt, case.limit, nodes)?;
            let want = plain.get_or_insert_with(|| d.tokens.clone());
            let same = d.tokens.iter().zip(&*want).take_while(|(a, b)| a == b).count();
            let identical = same == want.len() && same == d.tokens.len();
            different += usize::from(!identical);

            let after_first = d.tokens.len() - 1;
            let rate = after_first as f64 * 1e3 / d.rounds_ms().max(1e-9);
            let rate_all = d.tokens.len() as f64 * 1e3 / d.all_ms().max(1e-9);
            let times = sorted(d.rounds.iter().map(|r| r.ms).collect());
            let [p50, p95, p99] = [0.5, 0.95, 0.99].map(|q| quantile(&times, q));
            let per_round = after_first as f64 / d.rounds.len().max(1) as f64;
            let (rss, swap) = memory();
            println!(
                "{:15} {mode:5} {:5}+{:3} tokens {rate:7.2} tok/s (all {rate_all:7.2})  round {p50:6.2} / {p95:6.2} / {p99:6.2} ms, {per_round:5.2} tok  {}",
                case.name,
                case.prompt.len(),
                d.tokens.len(),
                if identical { "same".to_string() } else { format!("DIFFERENT after {same}") }
            );
            for (i, r) in d.rounds.iter().enumerate() {
                log.line(&format!("\"type\":\"round\",\"case\":\"{}\",\"mode\":\"{mode}\",\"round\":{i},\"t_ms\":{:.3},{}", case.name, r.t_ms, round_fields(r)))?;
            }
            log.line(&format!(
                "\"type\":\"case\",\"case\":\"{}\",\"group\":\"{}\",\"mode\":\"{mode}\",\"prompt_tokens\":{},\"prefill_ms\":{:.3},\"init_ms\":{:.3},\
                 \"rounds_ms\":{:.3},\"wall_ms\":{:.3},\"rounds\":{},\"tok_s\":{rate:.3},\"tok_s_all\":{rate_all:.3},\"p50_ms\":{p50:.3},\"p95_ms\":{p95:.3},\
                 \"p99_ms\":{p99:.3},\"identical\":{identical},\"rss_kib\":{rss},\"swap_kib\":{swap},{},\"first_top\":[{},{},{},{}],\"tokens\":{}",
                case.name,
                case.group,
                case.prompt.len(),
                d.prefill_ms,
                d.init_ms,
                d.rounds_ms(),
                d.rounds.last().map_or(0.0, |r| r.t_ms),
                d.rounds.len(),
                condition_fields(&d),
                d.first_top[0].0,
                d.first_top[0].1,
                d.first_top[1].0,
                d.first_top[1].1,
                list(&d.tokens)
            ))?;

            let i = totals.iter().position(|t| (t.0, t.1) == (case.group, mode)).unwrap_or_else(|| {
                totals.push((case.group, mode, Total::default()));
                totals.len() - 1
            });
            let t = &mut totals[i].2;
            t.cases += 1;
            t.tokens += d.tokens.len();
            t.rounds_ms += d.rounds_ms();
            t.all_ms += d.all_ms();
            t.rate_sum += rate;
            t.rate_all_sum += rate_all;
            for r in &d.rounds {
                t.rounds.push(r.ms);
                t.run.add(&r.run);
                t.draft.add(&r.draft);
                t.commit_ms += r.commit_ms;
            }
            machine.push((d.conditions, d.slow_wait));
        }
    }
    let (rss, swap) = memory();
    for (group, mode, t) in totals {
        let (cases, rounds) = (t.cases as f64, t.rounds.len().max(1) as f64);
        let times = sorted(t.rounds);
        let [p50, p95, p99] = [0.5, 0.95, 0.99].map(|q| quantile(&times, q));
        let after_first = (t.tokens - t.cases) as f64;
        let (mean, pooled) = (t.rate_sum / cases, after_first * 1e3 / t.rounds_ms.max(1e-9));
        let (mean_all, pooled_all) = (t.rate_all_sum / cases, t.tokens as f64 * 1e3 / t.all_ms.max(1e-9));
        println!(
            "\n{group}, {mode}: {mean:.2} tok/s mean, {pooled:.2} pooled (all: {mean_all:.2}, {pooled_all:.2})\n  \
             round {p50:.2} / {p95:.2} / {p99:.2} ms at 50/95/99 %, {:.3} tokens",
            after_first / rounds
        );
        let per = |v: f64| v / rounds;
        let (r, d) = (&t.run, &t.draft);
        println!(
            "  per round: target npu {:.2} attn {:.2} cpu {:.2} head {:.2}+{:.2} | draft npu {:.2} attn {:.2} head {:.2}+{:.2} select {:.2} other {:.2} | context npu {:.2} cpu {:.2} | commit {:.2}",
            per(r.npu_ms),
            per(r.attn_ms),
            per(r.embed_ms + r.conv_ms + r.norm_ms + r.mlp_ms),
            per(r.head_npu_ms),
            per(r.head_cpu_ms),
            per(d.npu_ms),
            per(d.attn_ms),
            per(d.head_npu_ms),
            per(d.head_cpu_ms),
            per(d.select_ms),
            per(d.draft_ms - d.npu_ms - d.attn_ms - d.head_npu_ms - d.head_cpu_ms - d.select_ms),
            per(d.context_npu_ms),
            per(d.context_ms - d.context_npu_ms),
            per(t.commit_ms),
        );
        log.line(&format!(
            "\"type\":\"total\",\"group\":\"{group}\",\"mode\":\"{mode}\",\"cases\":{},\"tokens\":{},\"rounds\":{},\"mean_tok_s\":{mean:.3},\
             \"pooled_tok_s\":{pooled:.3},\"mean_tok_s_all\":{mean_all:.3},\"pooled_tok_s_all\":{pooled_all:.3},\"p50_ms\":{p50:.3},\
             \"p95_ms\":{p95:.3},\"p99_ms\":{p99:.3},\"commit_ms\":{:.3}{}",
            t.cases,
            t.tokens,
            times.len(),
            t.commit_ms,
            breakdown(r, d)
        ))?;
    }
    let n = machine.len().max(1) as f64;
    println!(
        "\npeak memory {} MiB, swapped {swap} KiB, {:.0} C ({:.0} max), NPU {:.0} MHz, short waits: {}",
        rss / 1024,
        machine.iter().map(|m| m.0.temp_c_mean).sum::<f64>() / n,
        machine.iter().map(|m| m.0.temp_c_max).fold(0.0, f64::max),
        machine.iter().map(|m| m.0.npu_mhz_mean).sum::<f64>() / n,
        if machine.iter().any(|m| m.1) { "yes" } else { "no" }
    );
    if swap > 0 {
        return Err(format!("{swap} KiB of this process were swapped out"));
    }
    match different {
        0 => Ok(()),
        n => Err(format!("{n} cases differ from plain decoding")),
    }
}

/// Answer one chat prompt; every round goes to the log with the time since the
/// first token. Rates are of the clock: `decode_tok_s` counts the tokens after
/// the first from that token on, `total_tok_s` all tokens including the prefill.
pub fn trace(args: &Args, prompt: &Path) -> Res<()> {
    let mut rt = models::load(args, args.backend)?;
    let rt = &mut *rt;
    let (codec, chat) = models::text(args, rt.config().vocab)?;
    let user = read(prompt)?;
    let options = ChatOptions { enable_thinking: args.server.thinking, ..ChatOptions::default() };
    let rendered = chat.render(&[ChatMessage::new("user", user.as_str())], &[], options)?;
    let ids = codec.encode(&rendered);
    let nodes = args.tree_nodes.min(rt.max_tree_nodes());
    // Fault everything in, so that the trace starts from a warm engine.
    decode(rt, &ids, 32, nodes)?;
    let plain = decode(rt, &ids, args.max_tokens, 0)?;
    let d = decode(rt, &ids, args.max_tokens, nodes)?;
    let identical = plain.tokens == d.tokens;
    let text = |tokens: &[u32]| {
        let mut bytes = Vec::new();
        for &t in tokens {
            codec.token_bytes(t, &mut bytes);
        }
        String::from_utf8_lossy(&bytes).into_owned()
    };
    let mut log = Log::open(args)?;
    let decode_ms = d.rounds.last().map_or(0.0, |r| r.t_ms);
    let after_first = d.tokens.len() - 1;
    let rate = after_first as f64 * 1e3 / decode_ms.max(1e-9);
    let total_rate = d.tokens.len() as f64 * 1e3 / (d.prefill_ms + decode_ms);
    let plain_rate = (plain.tokens.len() - 1) as f64 * 1e3 / plain.rounds_ms();
    let times = sorted(d.rounds.iter().map(|r| r.wall_ms).collect());
    let [p50, p95, p99] = [0.5, 0.95, 0.99].map(|q| quantile(&times, q));
    let (rss, swap) = memory();
    let summary = format!(
        "\"output_tokens\":{},\"rounds\":{},\"prefill_ms\":{:.3},\"decode_ms\":{decode_ms:.3},\"decode_tok_s\":{rate:.2},\"total_tok_s\":{total_rate:.2},\
         \"plain_tok_s\":{plain_rate:.2},\"p50_ms\":{p50:.3},\"p95_ms\":{p95:.3},\"p99_ms\":{p99:.3},\"max_ms\":{:.3},\"identical_to_plain\":{identical},\
         \"peak_rss_mb\":{:.1},\"swap_bytes\":{}",
        d.tokens.len(),
        d.rounds.len(),
        d.prefill_ms,
        times.last().copied().unwrap_or(0.0),
        rss as f64 * 1024.0 / 1e6,
        swap * 1024
    );
    log.line(&format!(
        "\"type\":\"header\",{},\"thinking\":{},{summary},{},\"prompt\":{},\"prompt_ids\":{},\"first_token\":{},\"first_text\":{}",
        setup_fields(args, nodes),
        args.server.thinking,
        condition_fields(&d),
        json_escape(&user),
        list(&ids),
        d.tokens[0],
        json_escape(&text(&d.tokens[..1]))
    ))?;
    let mut done = 0;
    for (i, r) in d.rounds.iter().enumerate() {
        done += r.tokens.len();
        log.line(&format!(
            "\"type\":\"round\",\"round\":{i},\"t_ms\":{:.3},\"tok_s\":{:.2},\"round_tok_s\":{:.2},\"text\":{},{}",
            r.t_ms,
            done as f64 * 1e3 / r.t_ms,
            r.tokens.len() as f64 * 1e3 / r.wall_ms,
            json_escape(&text(&r.tokens)),
            round_fields(r)
        ))?;
    }
    log.line(&format!("\"type\":\"total\",{summary},\"text\":{}", json_escape(&text(&d.tokens))))?;
    println!("{}", text(&d.tokens));
    eprintln!(
        "lnl: {} tokens in {} rounds of {p50:.1} / {p95:.1} / {p99:.1} ms, {rate:.1} tok/s, {total_rate:.1} with prefill, {plain_rate:.1} without speculation",
        d.tokens.len(),
        d.rounds.len()
    );
    if identical {
        Ok(())
    } else {
        Err("speculation changed the output".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn best_two() {
        assert_eq!(top_two(&[1.0, 3.0, 2.0, 3.0]), [(1, 3.0), (3, 3.0)]);
        assert_eq!(top_two(&[4.0, 3.0]), [(0, 4.0), (1, 3.0)]);
    }

    #[test]
    fn quantiles_round_up() {
        let v = sorted(vec![3.0, 1.0, 2.0, 4.0]);
        assert_eq!([0.0, 0.5, 0.95, 1.0].map(|q| quantile(&v, q)), [1.0, 3.0, 4.0, 4.0]);
        assert_eq!(quantile(&[], 0.5), 0.0);
    }
}
