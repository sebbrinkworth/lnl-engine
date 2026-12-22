//! Deterministic synthetic data for unit tests.

pub fn lcg(x: u32) -> u32 {
    x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223)
}

pub fn synth(n: usize, seed: u32) -> Vec<f32> {
    let mut x = seed;
    (0..n)
        .map(|_| {
            x = lcg(x);
            (((x >> 16) % 2001) as f32 - 1000.0) / 500.0
        })
        .collect()
}
