//! `--bench` and `--verify`, which work on token ids without a tokenizer, and
//! `--score`.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use npu4_backend::runtime::{ForwardInput, ModelRuntime};
use npu4_backend::Res;
use npu4_cpu::logits::argmax_f32;
use npu4_cpu::simd::f32_to_f16_slice;

use crate::args::{Args, Backend};
use crate::models;

/// Arbitrary but fixed ids: a short motif with a changing part.
fn sample(vocab: usize, n: usize) -> Vec<u32> {
    let id = |i: usize| 300 + if i % 4 == 3 { i * 7919 % 10_000 } else { i % 29 };
    (0..n).map(|i| (id(i) % vocab) as u32).collect()
}

fn next_token(rt: &mut dyn ModelRuntime, tokens: &[u32]) -> Res<u32> {
    Ok(argmax_f32(&rt.forward(ForwardInput::tokens(tokens))?.logits))
}

/// `n` more greedy tokens after `last`, one pass each.
fn decode(rt: &mut dyn ModelRuntime, last: u32, n: usize) -> Res<Vec<u32>> {
    let mut out = vec![last];
    for _ in 0..n {
        out.push(next_token(rt, &out[out.len() - 1..])?);
    }
    Ok(out)
}

/// The same with the model's drafter; also returns the number of rounds.
fn decode_speculative(rt: &mut dyn ModelRuntime, last: u32, n: usize, nodes: usize) -> Res<(Vec<u32>, usize)> {
    let (mut out, mut rounds) = (vec![last], 0);
    while out.len() <= n {
        let tree = rt.draft(out[out.len() - 1], nodes)?.ok_or("the drafter made no proposal")?;
        let argmax = rt.verify_tree(&tree)?.argmax;
        let path = tree.accept_greedy(&argmax);
        rt.commit_tree(&path)?;
        out.extend(path[1..].iter().map(|&i| tree.tokens[i]));
        out.push(argmax[path[path.len() - 1]]);
        rounds += 1;
    }
    out.truncate(n + 1);
    Ok((out, rounds))
}

fn can_speculate(args: &Args, rt: &dyn ModelRuntime) -> Option<usize> {
    let nodes = args.tree_nodes.min(rt.max_tree_nodes());
    (args.draft.is_some() && nodes >= 2).then_some(nodes)
}

pub fn bench(args: &Args) -> Res<()> {
    let t = Instant::now();
    let mut rt = models::load(args, args.backend)?;
    let rt = &mut *rt;
    println!("{} on {:?}, loaded in {:.1} s", args.model, args.backend, t.elapsed().as_secs_f64());
    let vocab = rt.config().vocab;
    for n in [128usize, 1024, 4096].into_iter().filter(|&n| n + 512 <= args.ctx) {
        rt.reset();
        let prompt = sample(vocab, n);
        let t = Instant::now();
        let first = next_token(rt, &prompt)?;
        println!("prefill {n:5}: {:8.1} tok/s", n as f64 / t.elapsed().as_secs_f64());
        let steps = 64;
        let t = Instant::now();
        let out = decode(rt, first, steps)?;
        println!("  decode      {:8.1} tok/s", steps as f64 / t.elapsed().as_secs_f64());
        if let Some(nodes) = can_speculate(args, rt) {
            let t = Instant::now();
            let steps = 128;
            let (more, rounds) = decode_speculative(rt, out[steps / 2], steps, nodes)?;
            let secs = t.elapsed().as_secs_f64();
            println!(
                "  speculative {:8.1} tok/s, {:.2} tokens per round of {:.1} ms (synthetic prompt)",
                (more.len() - 1) as f64 / secs,
                (more.len() - 1) as f64 / rounds as f64,
                secs * 1e3 / rounds as f64
            );
        }
    }
    Ok(())
}

pub fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(&x, &y)| x as f64 * y as f64).sum::<f64>();
    dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
}

pub fn verify(args: &Args) -> Res<()> {
    const STEPS: usize = 32;
    // Covers every chunk size, and the staggered schedule in the last case.
    let lengths = [1usize, 7, 90, 700];
    let mut failed = 0;
    let mut check = |name: String, ok: bool, detail: String| {
        println!("{} {name}: {detail}", if ok { "ok  " } else { "FAIL" });
        failed += usize::from(!ok);
    };

    let mut rt = models::load(args, args.backend)?;
    let vocab = rt.config().vocab;
    let mut runs = Vec::new();
    for n in lengths {
        rt.reset();
        let prompt = sample(vocab, n);
        let logits = rt.forward(ForwardInput::tokens(&prompt))?.logits;
        check(format!("{n} tokens"), logits.iter().all(|v| v.is_finite()), "finite logits".into());
        let first = argmax_f32(&logits);
        let out = decode(&mut *rt, first, STEPS)?;
        if let Some(nodes) = can_speculate(args, &*rt) {
            rt.reset();
            rt.forward(ForwardInput::tokens(&prompt))?;
            let (spec, rounds) = decode_speculative(&mut *rt, first, STEPS, nodes)?;
            let same = spec.iter().zip(&out).take_while(|(a, b)| a == b).count();
            check(format!("{n} tokens, speculative"), same == out.len(), format!("{same}/{} tokens in {rounds} rounds", out.len()));
        }
        runs.push((prompt, logits, out));
    }
    drop(rt);

    if args.backend != Backend::Cpu {
        // Both backends compute the same quantised products; the device rounds
        // differently, so tokens may diverge where two logits are nearly equal.
        let mut rt = models::load(args, Backend::Cpu)?;
        for (prompt, logits, out) in &runs {
            rt.reset();
            let want = rt.forward(ForwardInput::tokens(prompt))?.logits;
            let c = cosine(logits, &want);
            let mut agree = usize::from(argmax_f32(&want) == out[0]);
            for w in out.windows(2) {
                agree += usize::from(next_token(&mut *rt, &w[..1])? == w[1]);
            }
            let detail = format!("logits cosine {c:.6}, {agree}/{} greedy tokens", out.len());
            check(format!("{} tokens against the CPU", prompt.len()), c > 0.999 && agree * 10 >= out.len() * 9, detail);
        }
    }
    if failed > 0 {
        return Err(format!("{failed} checks failed"));
    }
    Ok(())
}

/// Logits after the tokens `--positions` of a text, each fed on its own as in
/// plain decoding. `tools/eval/kl.py` compares them.
pub fn score(args: &Args, text: &Path) -> Res<()> {
    let range = args.measure.positions.clone();
    let out = args.measure.logits.as_ref().ok_or("--score needs --logits")?;
    let read = std::fs::read_to_string(text).map_err(|e| format!("read {}: {e}", text.display()))?;
    let mut rt = models::load(args, args.backend)?;
    let (codec, _) = models::text(args, rt.config().vocab)?;
    let mut tokens = vec![rt.config().bos];
    tokens.extend(codec.encode(&read));
    if tokens.len() <= range.end || range.end > args.ctx {
        return Err(format!("the text has {} tokens and the context {}: too few", tokens.len(), args.ctx));
    }
    // One more, which the last logits predict.
    tokens.truncate(range.end + 1);
    let fail = |e: std::io::Error| format!("write {}: {e}", out.display());
    let mut name = out.clone().into_os_string();
    name.push(".tokens");
    std::fs::write(name, tokens.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<u8>>()).map_err(fail)?;
    let mut file = BufWriter::new(File::create(out).map_err(fail)?);
    let mut half = vec![0u16; rt.config().vocab];
    let start = Instant::now();
    let mut done = 0;
    for i in range.clone() {
        let logits = rt.forward(ForwardInput::tokens(&tokens[done..=i]))?.logits;
        done = i + 1;
        f32_to_f16_slice(&logits, &mut half);
        let bytes: Vec<u8> = half.iter().flat_map(|v| v.to_le_bytes()).collect();
        file.write_all(&bytes).map_err(fail)?;
    }
    file.flush().map_err(fail)?;
    println!("{} positions of {} in {:.1} s", range.len(), text.display(), start.elapsed().as_secs_f64());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samples_fit_the_vocabulary() {
        for vocab in [2usize, 1000, 128_000] {
            assert!(sample(vocab, 5000).iter().all(|&t| (t as usize) < vocab), "{vocab}");
        }
        assert!((cosine(&[1.0, 2.0], &[2.0, 4.0]) - 1.0).abs() < 1e-12);
    }
}
