//! Lossless acceptance and residual sampling for deterministic drafts.
//!
//! Suffix-lookup drafts carry no draft distribution: a token `d` is accepted
//! with probability `p(d)` under the target's truncated distribution, and on
//! rejection the correction is drawn from that distribution without `d`. The
//! output distribution is exactly that of plain sampling.

use npu4_cpu::logits::argmax_f32;

/// Exact greedy draft acceptance length for `logits[i]` predicting `draft[i]`.
pub fn greedy_accept_len(logits: &[Vec<f32>], draft: &[u32]) -> usize {
    let n = draft.len().min(logits.len());
    let mut l = 0usize;
    while l < n && argmax_f32(&logits[l]) == draft[l] {
        l += 1;
    }
    l
}

/// Build the exact truncated distribution used by `sample_logits` for
/// temperature > 0: `[(token_id, probability)]` sorted by logit descending,
/// already cut by top_k and nucleus top_p and normalized.
pub fn truncated_distribution(
    logits: &[f32],
    temperature: f32,
    top_k: usize,
    top_p: f32,
) -> Vec<(u32, f32)> {
    let n = logits.len();
    let inv_t = 1.0 / temperature;
    let mut idx: Vec<u32> = (0..n as u32).collect();
    idx.sort_by(|&a, &b| {
        logits[b as usize]
            .partial_cmp(&logits[a as usize])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let k = if top_k == 0 || top_k >= n { n } else { top_k };
    let maxl = logits[idx[0] as usize];
    let mut probs: Vec<f64> = Vec::with_capacity(k);
    let mut sum = 0f64;
    for &i in &idx[..k] {
        let p = ((logits[i as usize] - maxl) as f64 * inv_t as f64).exp();
        probs.push(p);
        sum += p;
    }
    let mut cutoff = k;
    if top_p > 0.0 && top_p < 1.0 {
        let mut cum = 0f64;
        for j in 0..k {
            cum += probs[j] / sum;
            if cum >= top_p as f64 {
                cutoff = j + 1;
                break;
            }
        }
    }
    let total: f64 = probs[..cutoff].iter().sum();
    let mut out = Vec::with_capacity(cutoff);
    for j in 0..cutoff {
        out.push((idx[j], (probs[j] / total) as f32));
    }
    out
}

#[inline]
pub fn rand_f32(rng: &mut u64) -> f32 {
    let mut x = *rng;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *rng = x;
    ((x >> 40) as f32) / ((1u64 << 24) as f32)
}

/// Lossless acceptance test for a deterministic draft token `d` at a target
/// distribution `dist`: accept with probability p(d).  Greedy (temperature<=0)
/// is the special case p(d) = 1[argmax == d].
pub fn accept_draft_greedy(logits: &[f32], draft: u32) -> bool {
    argmax_f32(logits) == draft
}

pub fn accept_draft_dist(dist: &[(u32, f32)], draft: u32, rng: &mut u64) -> bool {
    let p = dist
        .iter()
        .find(|&&(t, _)| t == draft)
        .map(|&(_, p)| p)
        .unwrap_or(0.0);
    if p >= 1.0 {
        return true;
    }
    rand_f32(rng) < p
}

/// Sample the residual correction token: target distribution conditioned on
/// `x != rejected` (normalized).  Used only after rejecting a deterministic
/// prompt-lookup draft so the overall output distribution is exactly lossless.
pub fn sample_residual(
    logits: &[f32],
    temperature: f32,
    top_k: usize,
    top_p: f32,
    rejected: u32,
    rng: &mut u64,
) -> u32 {
    if !(temperature > 0.0) {
        return argmax_f32(logits);
    }
    let dist = truncated_distribution(logits, temperature, top_k, top_p);
    let mut total = 0f64;
    for &(t, p) in &dist {
        if t != rejected {
            total += p as f64;
        }
    }
    if total <= 0.0 {
        return argmax_f32(logits);
    }
    let r = rand_f32(rng) as f64 * total;
    let mut cum = 0f64;
    for &(t, p) in &dist {
        if t == rejected {
            continue;
        }
        cum += p as f64;
        if r <= cum {
            return t;
        }
    }
    dist.iter()
        .rev()
        .find(|&&(t, _)| t != rejected)
        .map(|&(t, _)| t)
        .unwrap_or_else(|| argmax_f32(logits))
}

/// Standard (non-residual) sampling from the same truncated distribution.
pub fn sample_distribution(
    logits: &[f32],
    temperature: f32,
    top_k: usize,
    top_p: f32,
    rng: &mut u64,
) -> u32 {
    if !(temperature > 0.0) {
        return argmax_f32(logits);
    }
    let dist = truncated_distribution(logits, temperature, top_k, top_p);
    let r = rand_f32(rng) as f64;
    let mut cum = 0f64;
    for &(t, p) in &dist {
        cum += p as f64;
        if r <= cum {
            return t;
        }
    }
    dist.last().map(|&(t, _)| t).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_accept_prefix() {
        let mk = |best: usize| {
            let mut v = vec![-1.0f32; 8];
            v[best] = 1.0;
            v
        };
        let logits = vec![mk(3), mk(4), mk(2)];
        assert_eq!(greedy_accept_len(&logits, &[3, 4, 5]), 2);
        assert_eq!(greedy_accept_len(&logits, &[3, 4, 2]), 3);
    }

    #[test]
    fn residual_sampling_distribution_sums_properly() {
        let mut logits = vec![0.0f32; 6];
        logits[2] = 2.0;
        let mut rng = 12345u64;
        for _ in 0..64 {
            let t = sample_residual(&logits, 1.0, 0, 1.0, 2, &mut rng);
            assert_ne!(t, 2);
        }
        let mut rng2 = 99u64;
        let mut counts = [0usize; 6];
        for _ in 0..6000 {
            let t = sample_distribution(&logits, 1.0, 0, 1.0, &mut rng2) as usize;
            counts[t] += 1;
        }
        // token 2 has highest probability (e^2 / (e^2 + 5)).
        assert!(counts[2] > 3500 && counts[2] < 5000);
    }
}
