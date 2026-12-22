use super::*;
use crate::quant::quantize_i16_vec;
use crate::rope::RopeSpec;
use crate::testutil::{lcg, synth};
use npu4_core::f16::f32_to_f16;

/// LFM3 geometry: 16 gated query heads over 4 KV heads.
const LFM: AttnGeom = AttnGeom { q_heads: 16, kv_heads: 4, gated: true, qk_norm: true, norm_eps: 1e-5 };
const NQ: usize = LFM.q_heads;
const NKV: usize = LFM.kv_heads;
const QD: usize = LFM.q_dim();
const QKV: usize = LFM.qkv_dim();
const WIN: usize = 256;
const FULL_ROPE: RopeSpec = RopeSpec::new(1e6, 32);
const SLIDE_ROPE: RopeSpec = RopeSpec::new(1e4, 64);

#[allow(clippy::too_many_arguments)]
fn run_full(s: &mut AttnScratch, kv: &mut FullKvLayer, pos: usize, m: usize, qkv: &[u16], norm: QkNorm, out: &mut [f32]) {
    let mut rope = RopeTables::new(FULL_ROPE, m);
    rope.prepare_range(pos, m);
    attention_full(s, kv, pos, m, qkv, norm, &rope, out);
}

#[allow(clippy::too_many_arguments)]
fn run_sliding(s: &mut AttnScratch, kv: &mut SlidingKvLayer, pos: usize, m: usize, qkv: &[u16], norm: QkNorm, out: &mut [f32]) {
    let mut rope = RopeTables::new(SLIDE_ROPE, m);
    rope.prepare_range(pos, m);
    attention_sliding(s, kv, pos, m, qkv, norm, &rope, out);
}

#[test]
fn attention_kernel_avx_matches_scalar() {
    let n_keys = 77usize;
    let mut x = 12345u32;
    let mut kb = vec![0i8; n_keys * HEAD_DIM];
    let mut vb = vec![0i8; n_keys * HEAD_DIM];
    for i in 0..kb.len() {
        x = lcg(x);
        kb[i] = (((x >> 16) % 255) as i32 - 127) as i8;
        x = lcg(x);
        vb[i] = (((x >> 16) % 255) as i32 - 127) as i8;
    }
    let ks: Vec<f32> = (0..n_keys).map(|i| 0.001 * (i as f32 + 1.0) * 3.7).collect();
    let vs: Vec<f32> = (0..n_keys).map(|i| 0.001 * (i as f32 + 1.0) * 2.3).collect();
    let qsrc = synth(4 * HEAD_DIM, 99);
    let mut q16 = [0i16; 4 * HEAD_DIM];
    let mut qs = [0f32; 4];
    for h in 0..4 {
        qs[h] = quantize_i16_vec(
            &qsrc[h * HEAD_DIM..(h + 1) * HEAD_DIM],
            &mut q16[h * HEAD_DIM..(h + 1) * HEAD_DIM],
        );
    }
    let gate = [0.25f32, 0.5, 0.75, 0.111];
    let mut out_a = vec![0f32; 4 * HEAD_DIM];
    let mut out_s = vec![0f32; 4 * HEAD_DIM];
    unsafe {
        attend4_scalar(
            kb.as_ptr(),
            vb.as_ptr(),
            ks.as_ptr(),
            vs.as_ptr(),
            n_keys,
            q16.as_ptr(),
            qs.as_ptr(),
            gate.as_ptr(),
            out_s.as_mut_ptr(),
        );
        if has_avx2_fma() {
            attend4_avx(
                kb.as_ptr(),
                vb.as_ptr(),
                ks.as_ptr(),
                vs.as_ptr(),
                n_keys,
                q16.as_ptr(),
                qs.as_ptr(),
                gate.as_ptr(),
                out_a.as_mut_ptr(),
            );
        } else {
            out_a.copy_from_slice(&out_s);
        }
    }
    let mut maxd = 0f32;
    for i in 0..out_a.len() {
        maxd = maxd.max((out_a[i] - out_s[i]).abs());
    }
    assert!(maxd < 5e-3, "attention avx/scalar diff {maxd}");

}

#[test]
fn full_and_sliding_attention_mask_and_state() {
    // Synthetic QKV stream; chunked prefill and single-token decode paths
    // must agree on the last 4 rows for both full and sliding layers.
    let m_total = 300usize;
    let mut qkv = vec![0u16; m_total * QKV];
    let mut x = 777u32;
    for v in &mut qkv {
        x = lcg(x);
        *v = f32_to_f16((((x >> 16) % 1001) as f32 - 500.0) / 500.0);
    }
    let qn = synth(128, 11);
    let kn = synth(128, 13);
    let mut full_a = FullKvLayer::new(NKV, 512);
    let mut full_b = FullKvLayer::new(NKV, 512);
    let mut slide_a = SlidingKvLayer::new(NKV, WIN);
    let mut slide_b = SlidingKvLayer::new(NKV, WIN);
    let mut sc_a = AttnScratch::new(LFM, 64);
    let mut sc_b = AttnScratch::new(LFM, 64);
    let mut full_chunk = vec![0f32; m_total * QD];
    let mut slide_chunk = vec![0f32; m_total * QD];
    let mut pos = 0usize;
    while pos < m_total {
        let m = (m_total - pos).min(37);
        run_full(
            &mut sc_a,
            &mut full_a,
            pos,
            m,
            &qkv[pos * QKV..(pos + m) * QKV],
            QkNorm { q: &qn, k: &kn },
            &mut full_chunk[pos * QD..(pos + m) * QD],
        );
        run_sliding(
            &mut sc_a,
            &mut slide_a,
            pos,
            m,
            &qkv[pos * QKV..(pos + m) * QKV],
            QkNorm { q: &qn, k: &kn },
            &mut slide_chunk[pos * QD..(pos + m) * QD],
        );
        pos += m;
    }
    let mut full_dec = vec![0f32; 4 * QD];
    let mut slide_dec = vec![0f32; 4 * QD];
    for p in 0..m_total {
        let mut tmp = vec![0f32; QD];
        let mut tmp2 = vec![0f32; QD];
        run_full(
            &mut sc_b,
            &mut full_b,
            p,
            1,
            &qkv[p * QKV..(p + 1) * QKV],
            QkNorm { q: &qn, k: &kn },
            &mut tmp,
        );
        run_sliding(
            &mut sc_b,
            &mut slide_b,
            p,
            1,
            &qkv[p * QKV..(p + 1) * QKV],
            QkNorm { q: &qn, k: &kn },
            &mut tmp2,
        );
        if p + 4 >= m_total {
            let dst = (p - (m_total - 4)) * QD;
            full_dec[dst..dst + QD].copy_from_slice(&tmp);
            slide_dec[dst..dst + QD].copy_from_slice(&tmp2);
        }
    }
    for i in 0..4 * QD {
        let row = (m_total - 4) * QD + i;
        let d = (full_chunk[row] - full_dec[i]).abs();
        assert!(d < 5e-3, "full chunk vs decode diff {d} at {i}");
        let d = (slide_chunk[row] - slide_dec[i]).abs();
        assert!(d < 5e-3, "sliding chunk vs decode diff {d} at {i}");
    }
    // Verify sliding ring only remembers the last 256 tokens: the ring
    // state bytes are fixed at 4*256*128 i8 per K/V.
    assert_eq!(slide_a.k.len(), 4 * 256 * 128);
    assert_eq!(slide_a.v.len(), 4 * 256 * 128);
}

#[test]
fn tree_attention_full_grouped_matches_plain_long() {
    if !has_avxvnni_int8() {
        return;
    }
    let base = 600usize;
    let m = 16usize;
    let total = base + m;
    let mut qkv = vec![0u16; total * QKV];
    let mut x = 0x9e37_79b9u32;
    for v in &mut qkv {
        x = lcg(x);
        *v = f32_to_f16((((x >> 16) % 1001) as f32 - 500.0) / 500.0);
    }
    let qn = synth(128, 91);
    let kn = synth(128, 97);
    let mut prefix = FullKvLayer::new(NKV, base + m + 8);
    let mut sc = AttnScratch::new(LFM, 64);
    let mut rope = RopeTables::new(FULL_ROPE, 64);
    let mut pre_out = vec![0f32; 64 * QD];
    let mut pos = 0usize;
    while pos < base {
        let chunk = (base - pos).min(64);
        rope.prepare_range(pos, chunk);
        attention_full(
            &mut sc,
            &mut prefix,
            pos,
            chunk,
            &qkv[pos * QKV..(pos + chunk) * QKV],
            QkNorm { q: &qn, k: &kn },
            &rope,
            &mut pre_out[..chunk * QD],
        );
        pos += chunk;
    }
    let mut parent = vec![-1i32; m];
    let mut depth = vec![0i32; m];
    let mut anc = vec![0u64; m];
    for i in 0..m {
        if i > 0 {
            parent[i] = (i - 1) as i32;
        }
        depth[i] = i as i32;
        anc[i] = if i + 1 >= 64 { !0u64 } else { (1u64 << (i + 1)) - 1 };
    }
    let positions: Vec<i32> = (0..m).map(|i| (base + i) as i32).collect();
    let mut rope_t = RopeTables::new(FULL_ROPE, m);
    rope_t.prepare_positions(&positions, m);
    let mut tree_kv = TreeLayerKv::new(NKV, m);
    attention_tree_prepare(
        &mut sc,
        &qkv[base * QKV..(base + m) * QKV],
        m,
        m,
            QkNorm { q: &qn, k: &kn },
        &rope_t,
        &mut tree_kv,
    );
    let mut tree_out = vec![0f32; m * QD];
    attention_tree_full(
        &sc,
        &prefix,
        base,
        m,
        &depth,
        &anc,
        &tree_kv,
        &mut tree_out,
    );
    let mut plain_state = prefix.clone();
    let mut plain_out = vec![0f32; m * QD];
    let mut sc2 = AttnScratch::new(LFM, 64);
    let mut rope1 = RopeTables::new(FULL_ROPE, 1);
    for i in 0..m {
        let p = base + i;
        rope1.prepare_range(p, 1);
        attention_full(
            &mut sc2,
            &mut plain_state,
            p,
            1,
            &qkv[p * QKV..(p + 1) * QKV],
            QkNorm { q: &qn, k: &kn },
            &rope1,
            &mut plain_out[i * QD..(i + 1) * QD],
        );
    }
    let mut maxd = 0f32;
    for i in 0..m * QD {
        maxd = maxd.max((tree_out[i] - plain_out[i]).abs());
    }
    assert!(maxd < 1e-4, "grouped tree full vs plain diff {maxd}");
}

#[test]
fn tree_attention_sliding_matches_plain_at_ring_wrap() {
    let base = 300usize;
    let m = 16usize;
    let total = base + m;
    let mut qkv = vec![0u16; total * QKV];
    let mut x = 0x51ed_270bu32;
    for v in &mut qkv {
        x = lcg(x);
        *v = f32_to_f16((((x >> 16) % 1001) as f32 - 500.0) / 500.0);
    }
    let qn = synth(128, 71);
    let kn = synth(128, 83);
    let mut prefix = SlidingKvLayer::new(NKV, WIN);
    let mut sc_plain = AttnScratch::new(LFM, 64);
    let mut rope1 = RopeTables::new(SLIDE_ROPE, 1);
    let mut out = vec![0f32; QD];
    for p in 0..base {
        rope1.prepare_range(p, 1);
        attention_sliding(
            &mut sc_plain,
            &mut prefix,
            p,
            1,
            &qkv[p * QKV..(p + 1) * QKV],
            QkNorm { q: &qn, k: &kn },
            &rope1,
            &mut out,
        );
    }
    // Chain tree rooted at base, depths 0..m-1.
    let mut parent = vec![-1i32; m];
    let mut depth = vec![0i32; m];
    let mut anc = vec![0u64; m];
    for i in 0..m {
        if i > 0 {
            parent[i] = (i - 1) as i32;
        }
        depth[i] = i as i32;
        anc[i] = if i + 1 >= 64 { !0u64 } else { (1u64 << (i + 1)) - 1 };
    }
    let positions: Vec<i32> = (0..m).map(|i| (base + i) as i32).collect();
    let mut rope_t = RopeTables::new(SLIDE_ROPE, m);
    rope_t.prepare_positions(&positions, m);
    let mut tree_kv = TreeLayerKv::new(NKV, m);
    attention_tree_prepare(
        &mut sc_plain,
        &qkv[base * QKV..(base + m) * QKV],
        m,
        m,
            QkNorm { q: &qn, k: &kn },
        &rope_t,
        &mut tree_kv,
    );
    let mut tree_out = vec![0f32; m * QD];
    attention_tree_sliding(
        &mut sc_plain,
        &prefix,
        base,
        m,
        &depth,
        &anc,
        &tree_kv,
        &mut tree_out,
    );
    let mut plain_state = prefix.clone();
    let mut plain_out = vec![0f32; m * QD];
    let mut sc2 = AttnScratch::new(LFM, 64);
    for i in 0..m {
        let p = base + i;
        rope1.prepare_range(p, 1);
        attention_sliding(
            &mut sc2,
            &mut plain_state,
            p,
            1,
            &qkv[p * QKV..(p + 1) * QKV],
            QkNorm { q: &qn, k: &kn },
            &rope1,
            &mut plain_out[i * QD..(i + 1) * QD],
        );
    }
    let mut maxd = 0f32;
    for i in 0..m * QD {
        maxd = maxd.max((tree_out[i] - plain_out[i]).abs());
    }
    assert!(maxd < 2e-3, "sliding tree wrap vs plain diff {maxd}");
}

#[test]
fn tree_attention_matches_plain_on_chain() {
    let total = 5usize;
    let mut qkv = vec![0u16; total * QKV];
    let mut x = 4242u32;
    for v in &mut qkv {
        x = lcg(x);
        *v = f32_to_f16((((x >> 16) % 1001) as f32 - 500.0) / 500.0);
    }
    let qn = synth(128, 31);
    let kn = synth(128, 37);
    for full in [true, false] {
        let mut plain_full = FullKvLayer::new(NKV, 16);
        let mut plain_slide = SlidingKvLayer::new(NKV, WIN);
        let mut plain_out = vec![0f32; total * QD];
        let mut sc_plain = AttnScratch::new(LFM, 16);
        for pos in 0..total {
            if full {
                run_full(
                    &mut sc_plain,
                    &mut plain_full,
                    pos,
                    1,
                    &qkv[pos * QKV..(pos + 1) * QKV],
                    QkNorm { q: &qn, k: &kn },
                    &mut plain_out[pos * QD..(pos + 1) * QD],
                );
            } else {
                run_sliding(
                    &mut sc_plain,
                    &mut plain_slide,
                    pos,
                    1,
                    &qkv[pos * QKV..(pos + 1) * QKV],
                    QkNorm { q: &qn, k: &kn },
                    &mut plain_out[pos * QD..(pos + 1) * QD],
                );
            }
        }
        // Prefix of 3 committed, then a 2-node chain at positions 3,4.
        let base = 3usize;
        let mut prefix_full = FullKvLayer::new(NKV, 16);
        let mut prefix_slide = SlidingKvLayer::new(NKV, WIN);
        let mut sc_pref = AttnScratch::new(LFM, 16);
        let mut pref_out = vec![0f32; base * QD];
        run_full(
            &mut sc_pref,
            &mut prefix_full,
            0,
            base,
            &qkv[..base * QKV],
            QkNorm { q: &qn, k: &kn },
            &mut pref_out,
        );
        let mut dummy = vec![0f32; base * QD];
        run_sliding(
            &mut sc_pref,
            &mut prefix_slide,
            0,
            base,
            &qkv[..base * QKV],
            QkNorm { q: &qn, k: &kn },
            &mut dummy,
        );
        let m = 2usize;
        let mut sc_tree = AttnScratch::new(LFM, 8);
        let mut tkv = TreeLayerKv::new(NKV, m);
        let positions = [base as i32, base as i32 + 1];
        let mut rope = RopeTables::new(if full { FULL_ROPE } else { SLIDE_ROPE }, m);
        rope.prepare_positions(&positions, m);
        attention_tree_prepare(
            &mut sc_tree,
            &qkv[base * QKV..(base + m) * QKV],
            m,
            m,
            QkNorm { q: &qn, k: &kn },
            &rope,
            &mut tkv,
        );
        let anc = [1u64, 3u64];
        let depth = [0i32, 1];
        let mut out_full = vec![0f32; m * QD];
        let mut out_slide = vec![0f32; m * QD];
        attention_tree_full(
            &sc_tree,
            &prefix_full,
            base,
            m,
            &depth,
            &anc,
            &tkv,
            &mut out_full,
        );
        attention_tree_sliding(
            &mut sc_tree,
            &prefix_slide,
            base,
            m,
            &depth,
            &anc,
            &tkv,
            &mut out_slide,
        );
        let out_tree = if full {
            &out_full
        } else {
            &out_slide
        };
        let mut maxd = 0f32;
        for i in 0..m * QD {
            maxd = maxd.max((out_tree[i] - plain_out[(base * QD) + i]).abs());
        }
        assert!(maxd < 2e-3, "full={full} tree vs plain diff {maxd}");
    }
}

#[test]
fn vnni_tiled_attention_matches_scalar_reference() {
    if !has_avxvnni_int8() {
        return;
    }
    let rows = 4usize;
    let n_keys = 300usize;
    let mut x = 0x1234_5678u32;
    let mut next = || {
        x = lcg(x);
        ((x >> 16) % 255) as i32 - 127
    };
    let mut kb = vec![0i8; n_keys * HEAD_DIM];
    let mut vb = vec![0i8; n_keys * HEAD_DIM];
    for i in 0..kb.len() {
        // values ~[-30,30] in Q0.1-ish scale
        kb[i] = ((next() as f32) * 0.25) as i8;
        vb[i] = ((next() as f32) * 0.25) as i8;
    }
    let ks: Vec<f32> = (0..n_keys).map(|i| 0.01 + (i % 7) as f32 * 0.002).collect();
    let vs: Vec<f32> = (0..n_keys).map(|i| 0.008 + (i % 5) as f32 * 0.0015).collect();
    let mut q = vec![0f32; rows * QD];
    let mut gates = vec![0f32; rows * NQ];
    for r in 0..rows {
        for h in 0..4 {
            for d in 0..HEAD_DIM {
                x = lcg(x);
                let v = (((x >> 16) % 401) as f32 - 200.0) / 80.0;
                q[r * QD + h * HEAD_DIM + d] = v;
            }
            gates[r * NQ + h] = 0.35 + 0.15 * (r + h) as f32;
        }
    }
    let mut out = vec![0f32; rows * QD];
    let starts = [0usize; TILE_R];
    let ends = [n_keys; TILE_R];
    unsafe {
        vnni_attend_group(
            kb.as_ptr(),
            vb.as_ptr(),
            ks.as_ptr(),
            vs.as_ptr(),
            &starts[..rows],
            &ends[..rows],
            false,
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            &[],
            0,
            q.as_ptr(),
            QD,
            gates.as_ptr(),
            NQ,
            out.as_mut_ptr(),
            QD,
            None,
        );
    }
    let mut dot = 0f64;
    let mut na = 0f64;
    let mut nb = 0f64;
    let mut maxd = 0f32;
    for r in 0..rows {
        for h in 0..4 {
            let mut scores = vec![0f32; n_keys];
            let mut mx = f32::NEG_INFINITY;
            for t in 0..n_keys {
                let mut s = 0f32;
                for d in 0..HEAD_DIM {
                    s += q[r * QD + h * HEAD_DIM + d]
                        * (kb[t * HEAD_DIM + d] as f32 * ks[t]);
                }
                s *= ATTN_SCALE;
                scores[t] = s;
                if s > mx {
                    mx = s;
                }
            }
            let mut w = vec![0f32; n_keys];
            let mut sum = 0f32;
            for t in 0..n_keys {
                w[t] = (scores[t] - mx).exp();
                sum += w[t];
            }
            let g = gates[r * NQ + h] / sum;
            for d in 0..HEAD_DIM {
                let mut acc = 0f32;
                for t in 0..n_keys {
                    acc += (w[t] * g) * (vb[t * HEAD_DIM + d] as f32 * vs[t]);
                }
                let ours = out[r * QD + h * HEAD_DIM + d];
                let a = ours as f64;
                let b = acc as f64;
                dot += a * b;
                na += a * a;
                nb += b * b;
                maxd = maxd.max((ours - acc).abs());
            }
        }
    }
    let cos = dot / (na.sqrt() * nb.sqrt());
    assert!(cos > 0.9999, "vnni attention cos {cos} maxd {maxd}");
    assert!(maxd < 0.05, "vnni attention maxd {maxd}");
}

/// Geometries that exercise every driver switch: LFM3 (gated, QK norm, 4 query
/// heads per KV head), Nemotron (NoPE, ungated, 16 per KV head) and a small mix.
const GEOMS: [(AttnGeom, RopeSpec); 3] = [
    (LFM, FULL_ROPE),
    (
        AttnGeom { q_heads: 32, kv_heads: 2, gated: false, qk_norm: false, norm_eps: 1e-5 },
        RopeSpec::NONE,
    ),
    (
        AttnGeom { q_heads: 8, kv_heads: 1, gated: true, qk_norm: false, norm_eps: 1e-6 },
        RopeSpec::new(1e4, 64),
    ),
];

fn synth_qkv(g: &AttnGeom, rows: usize, seed: u32) -> Vec<u16> {
    synth(rows * g.qkv_dim(), seed).iter().map(|v| f32_to_f16(v * 0.5)).collect()
}

/// Unquantized, unoptimized attention of row `pos` over keys `lo..=pos`.
fn naive_row(g: &AttnGeom, rope: RopeSpec, qkv: &[u16], qn: &[f32], kn: &[f32], lo: usize, pos: usize) -> Vec<f32> {
    let (qd, kd, w) = (g.q_dim(), g.kv_dim(), g.qkv_dim());
    let field = |row: usize, off: usize, n: usize| -> Vec<f32> {
        qkv[row * w + off..row * w + off + n].iter().map(|&h| f16_to_f32(h)).collect()
    };
    let inv = rope.inv_freq();
    let prep = |mut x: Vec<f32>, norm: &[f32], p: usize| {
        for head in x.chunks_exact_mut(HEAD_DIM) {
            if g.qk_norm {
                let rms = head.iter().map(|v| v * v).sum::<f32>() / HEAD_DIM as f32;
                let s = 1.0 / (rms + g.norm_eps).sqrt();
                head.iter_mut().zip(norm).for_each(|(v, n)| *v *= s * n);
            }
            for i in 0..rope.angles {
                let (sn, cs) = (p as f32 * inv[i]).sin_cos();
                let (a, b) = (head[i], head[i + 64]);
                head[i] = a * cs - b * sn;
                head[i + 64] = b * cs + a * sn;
            }
        }
        x
    };
    let q = prep(field(pos, 0, qd), qn, pos);
    let ks: Vec<_> = (lo..=pos).map(|p| prep(field(p, qd, kd), kn, p)).collect();
    let vs: Vec<_> = (lo..=pos).map(|p| field(p, qd + kd, kd)).collect();
    let mut out = vec![0f32; qd];
    for h in 0..g.q_heads {
        let kv = h / (g.q_heads / g.kv_heads) * HEAD_DIM;
        let qh = &q[h * HEAD_DIM..(h + 1) * HEAD_DIM];
        let scores: Vec<f64> = ks
            .iter()
            .map(|k| qh.iter().zip(&k[kv..]).map(|(a, b)| (a * b) as f64).sum::<f64>() / 128f64.sqrt())
            .collect();
        let mx = scores.iter().cloned().fold(f64::MIN, f64::max);
        let total: f64 = scores.iter().map(|s| (s - mx).exp()).sum();
        let gate = if g.gated {
            let x = f16_to_f32(qkv[pos * w + qd + 2 * kd + h]) as f64;
            1.0 / (1.0 + (-x).exp())
        } else {
            1.0
        };
        for (s, v) in scores.iter().zip(&vs) {
            let c = ((s - mx).exp() / total * gate) as f32;
            for d in 0..HEAD_DIM {
                out[h * HEAD_DIM + d] += c * v[kv + d];
            }
        }
    }
    out
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

#[test]
fn every_geometry_matches_naive_attention() {
    let total = 90usize;
    let win = 32usize;
    for (gi, (g, spec)) in GEOMS.iter().enumerate() {
        let qkv = synth_qkv(g, total, 1000 + gi as u32);
        let (qn, kn) = (synth(HEAD_DIM, 3), synth(HEAD_DIM, 4));
        let norm = QkNorm { q: &qn, k: &kn };
        let (qd, w) = (g.q_dim(), g.qkv_dim());
        let mut sc = AttnScratch::new(*g, 32);
        let mut full = FullKvLayer::new(g.kv_heads, total);
        let mut ring = SlidingKvLayer::new(g.kv_heads, win);
        let mut rope = RopeTables::new(*spec, 32);
        let mut out_f = vec![0f32; total * qd];
        let mut out_s = vec![0f32; total * qd];
        // Mixed chunk sizes cover single rows, partial tiles and full tiles.
        let mut pos = 0usize;
        for &m in [1usize, 23, 10, 1, 32, 11, 1].iter().cycle() {
            let m = m.min(total - pos);
            if m == 0 {
                break;
            }
            let rows = &qkv[pos * w..(pos + m) * w];
            rope.prepare_range(pos, m);
            attention_full(&mut sc, &mut full, pos, m, rows, norm, &rope, &mut out_f[pos * qd..]);
            attention_sliding(&mut sc, &mut ring, pos, m, rows, norm, &rope, &mut out_s[pos * qd..]);
            pos += m;
        }
        for p in (0..total).step_by(7).chain([total - 1]) {
            let want = naive_row(g, *spec, &qkv, &qn, &kn, 0, p);
            let d = max_diff(&out_f[p * qd..(p + 1) * qd], &want);
            assert!(d < 0.03, "geom {gi} full row {p}: {d}");
            let want = naive_row(g, *spec, &qkv, &qn, &kn, (p + 1).saturating_sub(win), p);
            let d = max_diff(&out_s[p * qd..(p + 1) * qd], &want);
            assert!(d < 0.03, "geom {gi} sliding row {p}: {d}");
        }
    }
}

#[test]
fn branching_tree_matches_each_path_and_commits() {
    // root -> {1 -> {3, 4}, 2 -> 5}; every node must equal plain decoding of
    // its own root path, and committing a path must equal having decoded it.
    let parent = [-1i32, 0, 0, 1, 1, 2];
    let depth = [0i32, 1, 1, 2, 2, 2];
    let m = parent.len();
    let mut anc = vec![0u64; m];
    for n in 0..m {
        anc[n] = 1 << n | if parent[n] >= 0 { anc[parent[n] as usize] } else { 0 };
    }
    for (gi, (g, spec)) in GEOMS.iter().enumerate() {
        for base in [5usize, 40] {
            let win = 32usize;
            let (qd, w) = (g.q_dim(), g.qkv_dim());
            let qkv = synth_qkv(g, base + m, 77 + gi as u32);
            let (qn, kn) = (synth(HEAD_DIM, 5), synth(HEAD_DIM, 6));
            let norm = QkNorm { q: &qn, k: &kn };
            let mut sc = AttnScratch::new(*g, 32);
            let mut full = FullKvLayer::new(g.kv_heads, base + 8);
            let mut ring = SlidingKvLayer::new(g.kv_heads, win);
            let mut rope = RopeTables::new(*spec, 32);
            let mut sink = vec![0f32; 32 * qd];
            let mut pos = 0;
            while pos < base {
                let c = (base - pos).min(32);
                rope.prepare_range(pos, c);
                attention_full(&mut sc, &mut full, pos, c, &qkv[pos * w..], norm, &rope, &mut sink);
                attention_sliding(&mut sc, &mut ring, pos, c, &qkv[pos * w..], norm, &rope, &mut sink);
                pos += c;
            }
            let m_pad = 8usize;
            let mut rows = qkv[base * w..].to_vec();
            rows.resize(m_pad * w, 0);
            let positions: Vec<i32> = depth.iter().map(|d| base as i32 + d).collect();
            rope.prepare_positions(&positions, m);
            let mut tkv = TreeLayerKv::new(g.kv_heads, 0);
            attention_tree_prepare(&mut sc, &rows, m, m_pad, norm, &rope, &mut tkv);
            let mut out_f = vec![0f32; m * qd];
            let mut out_s = vec![0f32; m * qd];
            attention_tree_full(&sc, &full, base, m, &depth, &anc, &tkv, &mut out_f);
            attention_tree_sliding(&mut sc, &ring, base, m, &depth, &anc, &tkv, &mut out_s);
            for path in [[0usize, 1, 3], [0, 1, 4], [0, 2, 5]] {
                let (mut f2, mut r2) = (full.clone(), ring.clone());
                for (i, &n) in path.iter().enumerate() {
                    rope.prepare_range(base + i, 1);
                    let row = &qkv[(base + n) * w..(base + n + 1) * w];
                    attention_full(&mut sc, &mut f2, base + i, 1, row, norm, &rope, &mut sink);
                    let d = max_diff(&out_f[n * qd..(n + 1) * qd], &sink[..qd]);
                    assert!(d < 2e-3, "geom {gi} base {base} full node {n}: {d}");
                    attention_sliding(&mut sc, &mut r2, base + i, 1, row, norm, &rope, &mut sink);
                    let d = max_diff(&out_s[n * qd..(n + 1) * qd], &sink[..qd]);
                    assert!(d < 2e-3, "geom {gi} base {base} sliding node {n}: {d}");
                }
                let (mut f3, mut r3) = (full.clone(), ring.clone());
                tkv.commit_full(&mut f3, base, &path);
                tkv.commit_sliding(&mut r3, base, &path);
                assert!(f3.k == f2.k && f3.v == f2.v && f3.k_scale == f2.k_scale && f3.v_scale == f2.v_scale);
                assert!(r3.k == r2.k && r3.v == r2.v && r3.k_scale == r2.k_scale && r3.v_scale == r2.v_scale);
            }
        }
    }
}

/// Nodes of a bushy tree equal plain decoding of their paths bit for bit, at any
/// alignment of the window, around its first wrap, and where the rule for the
/// precision of queries changes.
#[test]
fn trees_equal_plain_decoding_exactly() {
    if !has_avxvnni_int8() {
        return;
    }
    let parent = [-1i32, 0, 0, 0, 1, 1, 2, 4, 4, 6, 7, 9, 10, 11, 12, 13];
    let m = parent.len();
    let (mut depth, mut anc) = (vec![0i32; m], vec![1u64; m]);
    for n in 1..m {
        let p = parent[n] as usize;
        (depth[n], anc[n]) = (depth[p] + 1, anc[p] | 1 << n);
    }
    let win = 256;
    for (gi, (g, spec)) in GEOMS.iter().enumerate() {
        let (qd, w) = (g.q_dim(), g.qkv_dim());
        let qkv = synth_qkv(g, 720 + m, 31 + gi as u32);
        let (qn, kn) = (synth(HEAD_DIM, 5), synth(HEAD_DIM, 6));
        let norm = QkNorm { q: &qn, k: &kn };
        let mut sc = AttnScratch::new(*g, 64);
        let mut rope = RopeTables::new(*spec, 64);
        let mut sink = vec![0f32; 64 * qd];
        for base in [1usize, 63, 122, 250, 256, 317, 507, 512, 703] {
            let mut full = FullKvLayer::new(g.kv_heads, base + 16);
            let mut ring = SlidingKvLayer::new(g.kv_heads, win);
            for pos in (0..base).step_by(64) {
                let c = (base - pos).min(64);
                rope.prepare_range(pos, c);
                attention_full(&mut sc, &mut full, pos, c, &qkv[pos * w..], norm, &rope, &mut sink);
                attention_sliding(&mut sc, &mut ring, pos, c, &qkv[pos * w..], norm, &rope, &mut sink);
            }
            let positions: Vec<i32> = depth.iter().map(|d| base as i32 + d).collect();
            rope.prepare_positions(&positions, m);
            let mut nodes = TreeLayerKv::new(g.kv_heads, 0);
            attention_tree_prepare(&mut sc, &qkv[base * w..], m, m, norm, &rope, &mut nodes);
            let (mut of, mut os) = (vec![0f32; m * qd], vec![0f32; m * qd]);
            attention_tree_full(&sc, &full, base, m, &depth, &anc, &nodes, &mut of);
            attention_tree_sliding(&mut sc, &ring, base, m, &depth, &anc, &nodes, &mut os);
            for leaf in [3usize, 5, 8, 15] {
                let (mut f, mut r) = (full.clone(), ring.clone());
                for (i, n) in (0..m).filter(|n| anc[leaf] >> n & 1 != 0).enumerate() {
                    rope.prepare_range(base + i, 1);
                    let row = &qkv[(base + n) * w..][..w];
                    attention_full(&mut sc, &mut f, base + i, 1, row, norm, &rope, &mut sink);
                    assert!(of[n * qd..][..qd] == sink[..qd], "geom {gi} base {base} full node {n}");
                    attention_sliding(&mut sc, &mut r, base + i, 1, row, norm, &rope, &mut sink);
                    assert!(os[n * qd..][..qd] == sink[..qd], "geom {gi} base {base} sliding node {n}");
                }
            }
        }
    }
}

#[test]
fn unsupported_geometries_are_rejected() {
    for (q_heads, kv_heads) in [(12, 4), (6, 1), (16, 0), (0, 1), (16, 8)] {
        let g = AttnGeom { q_heads, kv_heads, ..LFM };
        assert!(g.validate().is_err(), "{q_heads}/{kv_heads}");
    }
    assert!(GEOMS.iter().all(|(g, _)| g.validate().is_ok()));
    assert_eq!(LFM.qkv_dim(), 3088);
    assert_eq!(GEOMS[1].0.qkv_dim(), 4608);
}

/// Block attention against a plain f32 implementation of the formula: context
/// keys from [`append_block_context`], every row sees all of the block.
#[test]
fn block_attention_matches_formula() {
    let geom = AttnGeom { gated: false, ..LFM };
    let (n_ctx, m) = (70usize, 16usize);
    let (stride, at) = (5120usize, 1024usize);
    let to_f16 = |v: &[f32]| v.iter().map(|&x| f32_to_f16(x)).collect::<Vec<u16>>();
    let ctx = synth(n_ctx * stride, 21);
    let qkv = synth(m * geom.qkv_dim(), 22);
    let (qn, kn) = (synth(128, 11), synth(128, 13));
    let mut kv = FullKvLayer::new(NKV, 256);
    let mut rope = RopeTables::new(RopeSpec::new(1e6, 64), 64);
    for (pos, n) in [(0, 64), (64, 6)] {
        rope.prepare_range(pos, n);
        let rows = to_f16(&ctx[pos * stride..(pos + n) * stride]);
        append_block_context(&mut kv, pos, n, &rows, stride, at, &kn, 1e-5, &rope);
    }
    rope.prepare_range(n_ctx, m);
    let mut out = vec![0f32; m * QD];
    let mut scratch = AttnScratch::new(geom, m);
    attention_block(&mut scratch, &mut kv, n_ctx, m, &to_f16(&qkv), QkNorm { q: &qn, k: &kn }, &rope, &mut out);

    let rotate = |x: &[f32], w: &[f32], pos: usize| -> Vec<f32> {
        let rms = (x.iter().map(|v| v * v).sum::<f32>() / 128.0 + 1e-5).sqrt();
        let x: Vec<f32> = x.iter().zip(w).map(|(v, w)| v / rms * w).collect();
        let mut y = vec![0f32; 128];
        for i in 0..64 {
            let (s, c) = (pos as f64 * 1e6f64.powf(-(i as f64) / 64.0)).sin_cos();
            y[2 * i] = x[2 * i] * c as f32 - x[2 * i + 1] * s as f32;
            y[2 * i + 1] = x[2 * i] * s as f32 + x[2 * i + 1] * c as f32;
        }
        y
    };
    let (mut worst, mut size) = (0f32, 0f32);
    for h in 0..NQ {
        let kvh = h / 4;
        let keys: Vec<(Vec<f32>, &[f32])> = (0..n_ctx + m)
            .map(|t| {
                let (k, v) = if t < n_ctx {
                    let row = &ctx[t * stride + at..];
                    (&row[kvh * 128..][..128], &row[NKV * 128 + kvh * 128..][..128])
                } else {
                    let row = &qkv[(t - n_ctx) * geom.qkv_dim() + QD..];
                    (&row[kvh * 128..][..128], &row[NKV * 128 + kvh * 128..][..128])
                };
                (rotate(k, &kn, t), v)
            })
            .collect();
        for r in 0..m {
            let q = rotate(&qkv[r * geom.qkv_dim() + h * 128..][..128], &qn, n_ctx + r);
            let s: Vec<f32> = keys.iter().map(|(k, _)| dot_f32(&q, k) / 128f32.sqrt()).collect();
            let mx = s.iter().copied().fold(f32::MIN, f32::max);
            let z: f32 = s.iter().map(|v| (v - mx).exp()).sum();
            for d in 0..128 {
                let want: f32 = s.iter().zip(&keys).map(|(s, (_, v))| (s - mx).exp() / z * v[d]).sum();
                worst = worst.max((want - out[r * QD + h * 128 + d]).abs());
                size = size.max(want.abs());
            }
        }
    }
    assert!(worst < 0.02 * size, "difference {worst} at magnitude {size}");
}
