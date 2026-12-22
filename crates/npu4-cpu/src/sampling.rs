//! Greedy / temperature / top-p sampling and repetition penalties.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use crate::h64::splitmix64;
use crate::logits::argmax_f32;
use crate::simd::*;

#[inline]
pub(crate) fn next_rand(rng: &mut u64) -> f32 {
    *rng = splitmix64(*rng);
    ((*rng >> 40) as f32) / (1u32 << 24) as f32
}

pub(crate) fn softmax_probs_f32(logits: &[f32], temperature: f32) -> Vec<f32> {
    let n = logits.len();
    let mut probs = vec![0f32; n];
    let inv_t = 1.0 / temperature.max(1e-8);
    let mut mx = f32::NEG_INFINITY;
    for &v in logits {
        if v > mx {
            mx = v;
        }
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe {
            #[target_feature(enable = "avx2,fma")]
            unsafe fn go(logits: &[f32], probs: &mut [f32], mx: f32, inv_t: f32) {
                let n = logits.len();
                let ivt = _mm256_set1_ps(inv_t);
                let vm = _mm256_set1_ps(mx);
                let mut i = 0usize;
                let mut sum = 0f32;
                while i + 8 <= n {
                    let x = _mm256_loadu_ps(logits.as_ptr().add(i));
                    let scaled = _mm256_mul_ps(_mm256_sub_ps(x, vm), ivt);
                    let e = exp8_avx(scaled);
                    _mm256_storeu_ps(probs.as_mut_ptr().add(i), e);
                    sum += hsum256_ps(e);
                    i += 8;
                }
                while i < n {
                    let e = ((logits[i] - mx) * inv_t).exp();
                    probs[i] = e;
                    sum += e;
                    i += 1;
                }
                let inv = 1.0 / sum;
                let iv = _mm256_set1_ps(inv);
                let mut j = 0usize;
                while j + 8 <= n {
                    let p = _mm256_loadu_ps(probs.as_ptr().add(j));
                    _mm256_storeu_ps(probs.as_mut_ptr().add(j), _mm256_mul_ps(p, iv));
                    j += 8;
                }
                while j < n {
                    probs[j] *= inv;
                    j += 1;
                }
            }
            go(logits, &mut probs, mx, inv_t);
        }
        return probs;
    }
    let mut sum = 0f32;
    for i in 0..n {
        let e = ((logits[i] - mx) * inv_t).exp();
        probs[i] = e;
        sum += e;
    }
    let inv = 1.0 / sum;
    for p in &mut probs {
        *p *= inv;
    }
    probs
}

/// Greedy when `temperature <= 0`; otherwise temperature softmax + top-p
/// nucleus sampling (top_p in (0,1]). Ties break by lower token id.
pub fn sample_logits(logits: &[f32], temperature: f32, top_p: f32, rng: &mut u64) -> u32 {
    if temperature <= 0.0 {
        return argmax_f32(logits);
    }
    let probs = softmax_probs_f32(logits, temperature);
    let top_p = if top_p <= 0.0 || top_p > 1.0 { 1.0 } else { top_p };
    if top_p >= 1.0 {
        let r = next_rand(rng);
        let mut acc = 0f32;
        for (i, &p) in probs.iter().enumerate() {
            acc += p;
            if r <= acc {
                return i as u32;
            }
        }
        return (probs.len() - 1) as u32;
    }
    let mut idx: Vec<usize> = (0..probs.len()).collect();
    idx.sort_by(|&a, &b| {
        probs[b]
            .partial_cmp(&probs[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    let mut cum = 0f32;
    let mut keep = 1usize;
    for (k, &i) in idx.iter().enumerate() {
        cum += probs[i];
        keep = k + 1;
        if cum >= top_p {
            break;
        }
    }
    let mass: f32 = idx[..keep].iter().map(|&i| probs[i]).sum();
    let r = next_rand(rng) * mass;
    let mut acc = 0f32;
    for &i in &idx[..keep] {
        acc += probs[i];
        if r <= acc {
            return i as u32;
        }
    }
    idx[keep - 1] as u32
}

/// Apply HuggingFace/llama.cpp-style repetition and presence penalties in-place
/// over unique tokens in `recent_tokens`. Zero effect when `rep <= 1.0 && pres == 0.0`.
#[inline]
pub fn apply_penalties(
    logits: &mut [f32],
    recent_tokens: &[u32],
    repetition_penalty: f32,
    presence_penalty: f32,
) {
    let do_rep = repetition_penalty > 1.0 && repetition_penalty.is_finite();
    let do_pres = presence_penalty != 0.0 && presence_penalty.is_finite();
    if (!do_rep && !do_pres) || recent_tokens.is_empty() {
        return;
    }
    let mut seen: Vec<u32> = recent_tokens.to_vec();
    seen.sort_unstable();
    seen.dedup();
    let n = logits.len();
    for tid in seen {
        let i = tid as usize;
        if i >= n {
            continue;
        }
        let mut v = logits[i];
        if do_rep {
            if v > 0.0 {
                v /= repetition_penalty;
            } else {
                v *= repetition_penalty;
            }
        }
        if do_pres {
            v -= presence_penalty;
        }
        logits[i] = v;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampler_greedy_and_top_p() {
        let tied = [0.1f32, 5.0, 5.0, -1.0];
        assert_eq!(argmax_f32(&tied), 1); // tie -> lower id
        let logits = [0.1f32, 5.0, 4.0, -1.0];
        let mut rng = 0x1234u64;
        assert_eq!(sample_logits(&logits, 0.0, 1.0, &mut rng), 1);
        for _ in 0..50 {
            let t = sample_logits(&logits, 0.7, 0.9, &mut rng);
            assert!(t == 1 || t == 2 || t == 0);
        }
        // Extreme low temperature nearly always picks the argmax.
        let mut cnt = 0;
        for _ in 0..100 {
            if sample_logits(&logits, 0.05, 1.0, &mut rng) == 1 {
                cnt += 1;
            }
        }
        assert!(cnt > 90);
    }

    #[test]
    fn apply_penalties_scales_positive_negative_and_presence() {
        let mut logits = vec![4.0f32, -2.0, 1.0, 3.0];
        apply_penalties(&mut logits, &[0, 0, 1], 2.0, 0.5);
        assert!((logits[0] - 1.5).abs() < 1e-6); // 4/2 - 0.5
        assert!((logits[1] - (-4.5)).abs() < 1e-6); // -2*2 - 0.5
        assert!((logits[2] - 1.0).abs() < 1e-6); // untouched
        assert!((logits[3] - 3.0).abs() < 1e-6); // untouched
        // No-op when neutral
        let before = logits.clone();
        apply_penalties(&mut logits, &[0, 1, 2, 3], 1.0, 0.0);
        assert_eq!(logits, before);
    }
}
