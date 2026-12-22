//! `--suite` and `--trace`: greedy decoding of fixed prompts, timed per round.
//!
//! Speculation must not change the output, so the suite decodes every prompt
//! twice and compares all tokens. Two rates are reported: `tok_s` counts the
//! tokens after the first over the time of the rounds; `tok_s_all` is the
//! definition of the original engine, all tokens over the rounds plus the
//! drafter's share of the prefill.

use std::fmt::Write as _;
use std::fs::{File, OpenOptions};
use std::io::Write as _;
use std::path::Path;
use std::time::Instant;

use npu4_backend::chat::{ChatMessage, ChatOptions};
use npu4_backend::runtime::{DraftStats, ForwardInput, ModelRuntime, RunStats};
use npu4_backend::{Res, TokenCodec};
use npu4_core::json::{self, json_escape};
use npu4_core::power::{PowerMonitor, PowerMode};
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
    commit_ms: f64,
    /// Tokens this round added to the output.
    tokens: Vec<u32>,
    nodes: usize,
    run: RunStats,
    draft: DraftStats,
}

#[derive(Default)]
struct Decoded {
    tokens: Vec<u32>,
    prefill_ms: f64,
    /// Drafter's share of the prefill.
    init_ms: f64,
    rounds: Vec<Round>,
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
    let first = argmax_f32(&rt.forward(ForwardInput::tokens(prompt))?.logits);
    let mut out = Decoded { tokens: vec![first], prefill_ms: ms(t), ..Decoded::default() };
    // Taken in any case, or the first round would be credited with it.
    let init_ms = rt.take_draft_stats().context_ms;
    out.init_ms = if nodes >= 2 { init_ms } else { 0.0 };
    let mut next = first;
    while out.tokens.len() < limit && !eos.contains(&next) {
        let t = Instant::now();
        // The device is busy most of the round: do not let workers park between
        // drafting and verification.
        let _spin = enter_decode_spin();
        let mut round = Round { nodes: 1, ..Round::default() };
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
        }
        round.ms = ms(t);
        round.draft = rt.take_draft_stats();
        if nodes < 2 {
            // Plain decoding would not feed a drafter.
            round.ms -= std::mem::take(&mut round.draft).context_ms;
        }
        if round.ms <= 0.0 {
            return Err(format!("round {} took {} ms", out.rounds.len(), round.ms));
        }
        let end = produced.iter().position(|t| eos.contains(t)).map_or(produced.len(), |i| i + 1);
        produced.truncate(end.min(limit - out.tokens.len()));
        next = produced[produced.len() - 1];
        out.tokens.extend_from_slice(&produced);
        round.tokens = produced;
        out.rounds.push(round);
    }
    Ok(out)
}

fn cases(args: &Args, codec: &dyn TokenCodec, bos: u32) -> Res<Vec<Case>> {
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

fn round_fields(r: &Round) -> String {
    let stages = breakdown(&r.run, &r.draft);
    format!("\"ms\":{:.3},\"nodes\":{},\"tokens\":{},\"commit_ms\":{:.3}{stages}", r.ms, r.nodes, list(&r.tokens), r.commit_ms)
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
    let (codec, _) = models::text(args, rt.config().vocab)?;
    let nodes = if args.draft.is_some() { args.tree_nodes.min(rt.max_tree_nodes()) } else { 0 };
    let known = args.measure.plain.as_deref().map(plain_log).transpose()?.unwrap_or_default();
    let mut log = Log::open(args)?;
    let power = PowerMonitor::new(PowerMode::Auto).poll_now().state_str();
    let modes: &[(&str, usize)] = if nodes >= 2 { &[("plain", 0), ("spec", nodes)] } else { &[("plain", 0)] };
    let mut totals: Vec<(&str, &str, Total)> = Vec::new();
    let mut different = 0;
    for case in cases(args, &*codec, rt.config().bos)? {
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
                log.line(&format!("\"type\":\"round\",\"case\":\"{}\",\"mode\":\"{mode}\",\"round\":{i},{}", case.name, round_fields(r)))?;
            }
            log.line(&format!(
                "\"type\":\"case\",\"case\":\"{}\",\"group\":\"{}\",\"mode\":\"{mode}\",\"prompt_tokens\":{},\"prefill_ms\":{:.3},\"init_ms\":{:.3},\
                 \"rounds_ms\":{:.3},\"rounds\":{},\"tok_s\":{rate:.3},\"tok_s_all\":{rate_all:.3},\"p50_ms\":{p50:.3},\"p95_ms\":{p95:.3},\
                 \"p99_ms\":{p99:.3},\"identical\":{identical},\"rss_kib\":{rss},\"swap_kib\":{swap},\"power\":\"{power}\",\"tokens\":{}",
                case.name,
                case.group,
                case.prompt.len(),
                d.prefill_ms,
                d.init_ms,
                d.rounds_ms(),
                d.rounds.len(),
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
            per(t.commit_ms - d.context_ms),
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
    println!("\npeak memory {} MiB, swapped {swap} KiB, power {power}", rss / 1024);
    if swap > 0 {
        return Err(format!("{swap} KiB of this process were swapped out"));
    }
    match different {
        0 => Ok(()),
        n => Err(format!("{n} cases differ from plain decoding")),
    }
}

/// Answer one chat prompt; every round goes to the log with the time since the
/// first token.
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
    let name = |p: &Path| json_escape(&p.file_name().unwrap_or_default().to_string_lossy());
    let mut log = Log::open(args)?;
    log.line(&format!(
        "\"type\":\"header\",\"model\":\"{}\",\"weights\":{},\"draft\":{},\"tree_nodes\":{nodes},\"thinking\":{},\"power\":\"{}\",\"prompt\":{},\"prompt_ids\":{},\
         \"prefill_ms\":{:.3},\"first_token\":{},\"first_text\":{}",
        args.model,
        name(&args.weights),
        args.draft.as_deref().map_or("null".into(), name),
        args.server.thinking,
        PowerMonitor::new(PowerMode::Auto).poll_now().state_str(),
        json_escape(&user),
        list(&ids),
        d.prefill_ms,
        d.tokens[0],
        json_escape(&text(&d.tokens[..1]))
    ))?;
    let (mut at, mut done) = (0.0, 0);
    for (i, r) in d.rounds.iter().enumerate() {
        at += r.ms;
        done += r.tokens.len();
        log.line(&format!(
            "\"type\":\"round\",\"round\":{i},\"t_ms\":{at:.3},\"tok_s\":{:.2},\"round_tok_s\":{:.2},\"text\":{},{}",
            done as f64 * 1e3 / at,
            r.tokens.len() as f64 * 1e3 / r.ms,
            json_escape(&text(&r.tokens)),
            round_fields(r)
        ))?;
    }
    let (rate, plain_rate) = (done as f64 * 1e3 / at, (plain.tokens.len() - 1) as f64 * 1e3 / plain.rounds_ms());
    log.line(&format!(
        "\"type\":\"total\",\"tokens\":{},\"rounds\":{},\"decode_ms\":{at:.3},\"tok_s\":{rate:.2},\"plain_tok_s\":{plain_rate:.2},\
         \"identical_to_plain\":{identical},\"text\":{}",
        d.tokens.len(),
        d.rounds.len(),
        json_escape(&text(&d.tokens))
    ))?;
    println!("{}", text(&d.tokens));
    eprintln!("lnl: {} tokens in {} rounds, {rate:.1} tok/s, {plain_rate:.1} without speculation", d.tokens.len(), d.rounds.len());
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
    fn quantiles_round_up() {
        let v = sorted(vec![3.0, 1.0, 2.0, 4.0]);
        assert_eq!([0.0, 0.5, 0.95, 1.0].map(|q| quantile(&v, q)), [1.0, 3.0, 4.0, 4.0]);
        assert_eq!(quantile(&[], 0.5), 0.0);
    }
}
