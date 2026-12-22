//! The live sequence: KV caches, convolution histories and tokens.

use npu4_backend::runtime::{LayerKind, ModelConfig};
use npu4_backend::{FloatBuf, Res};
use npu4_cpu::attn::HEAD_DIM;
use npu4_cpu::conv::CONV_HISTORY;
use npu4_cpu::kv::{FullKvLayer, SlidingKvLayer};

const MAGIC: [u8; 8] = *b"LFM3SEQ\x01";
const INITIAL_CTX: usize = 4096;
/// Caches double up to this size, then grow linearly by it.
const LINEAR_CTX: usize = 32_768;

pub struct SeqState {
    pub tokens: Vec<u32>,
    pub full: Vec<FullKvLayer>,
    pub sliding: Vec<SlidingKvLayer>,
    /// Per convolution layer `[6 + rows, hidden]`: committed history, oldest
    /// first, then room for the gated rows of the pass in progress.
    pub conv: Vec<FloatBuf>,
    hidden: usize,
    max_ctx: usize,
}

impl SeqState {
    /// `buffer` allocates zeroed convolution windows.
    pub fn new(cfg: &ModelConfig, max_rows: usize, mut buffer: impl FnMut(usize) -> Res<FloatBuf>) -> Res<Self> {
        let kv = cfg.attn.kv_heads;
        let cap = INITIAL_CTX.min(cfg.max_ctx);
        Ok(Self {
            tokens: Vec::new(),
            full: (0..cfg.count(LayerKind::FullAttn)).map(|_| FullKvLayer::new(kv, cap)).collect(),
            sliding: (0..cfg.count(LayerKind::SlidingAttn)).map(|_| SlidingKvLayer::new(kv, cfg.window)).collect(),
            conv: (0..cfg.count(LayerKind::Conv)).map(|_| buffer((CONV_HISTORY + max_rows) * cfg.hidden)).collect::<Res<_>>()?,
            hidden: cfg.hidden,
            max_ctx: cfg.max_ctx,
        })
    }

    pub fn pos(&self) -> usize {
        self.tokens.len()
    }

    pub fn reset(&mut self) {
        self.tokens.clear();
        for c in &mut self.conv {
            c[..CONV_HISTORY * self.hidden].fill(0.0);
        }
    }

    /// Make room for positions `< len`.
    pub fn reserve(&mut self, len: usize) -> Res<()> {
        if len > self.max_ctx {
            return Err(format!("{len} tokens exceed the context of {}", self.max_ctx));
        }
        let keep = self.pos();
        self.full.iter_mut().for_each(|kv| grow_kv(kv, len, keep, self.max_ctx));
        Ok(())
    }

    /// Replace a history by its last six rows after appending the gated rows of
    /// the accepted `path`.
    pub fn commit_conv(&mut self, layer: usize, path: &[usize]) {
        let (h, window) = (self.hidden, &mut self.conv[layer]);
        let drop = path.len().min(CONV_HISTORY);
        let mut next = window[drop * h..CONV_HISTORY * h].to_vec();
        for &node in &path[path.len() - drop..] {
            let at = (CONV_HISTORY + node) * h;
            next.extend_from_slice(&window[at..at + h]);
        }
        window[..CONV_HISTORY * h].copy_from_slice(&next);
    }

    /// Append a self-describing copy of the state. Only used slots are written.
    pub fn save(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&MAGIC);
        for v in self.shape() {
            out.extend_from_slice(&(v as u32).to_le_bytes());
        }
        out.extend_from_slice(&(self.pos() as u32).to_le_bytes());
        out.extend(self.tokens.iter().flat_map(|t| t.to_le_bytes()));
        for l in &self.full {
            put_kv(out, l.kv_heads, l.cap, self.pos(), &l.k, &l.v, &l.k_scale, &l.v_scale);
        }
        for l in &self.sliding {
            put_kv(out, l.kv_heads, l.window, self.pos().min(l.window), &l.k, &l.v, &l.k_scale, &l.v_scale);
        }
        for c in &self.conv {
            put_f32(out, &c[..CONV_HISTORY * self.hidden]);
        }
    }

    fn shape(&self) -> [usize; 6] {
        let kv_heads = self.full.first().map_or(0, |l| l.kv_heads);
        let window = self.sliding.first().map_or(0, |l| l.window);
        [self.full.len(), self.sliding.len(), self.conv.len(), self.hidden, kv_heads, window]
    }

    /// Restore a state written by [`save`](Self::save); returns the bytes after
    /// it. On error the state is unspecified.
    pub fn load<'a>(&mut self, blob: &'a [u8]) -> Res<&'a [u8]> {
        let mut r = Reader(blob);
        if r.take(8)? != MAGIC {
            return Err("not an LFM3 sequence state".into());
        }
        for want in self.shape() {
            if r.u32()? as usize != want {
                return Err("sequence state of a different architecture".into());
            }
        }
        let pos = r.u32()? as usize;
        if pos > self.max_ctx {
            return Err(format!("saved state of {pos} tokens exceeds the context of {}", self.max_ctx));
        }
        let tokens = r.take(pos * 4)?.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        self.reset();
        self.reserve(pos)?;
        self.tokens = tokens;
        for l in &mut self.full {
            get_kv(&mut r, l.kv_heads, l.cap, pos, &mut l.k, &mut l.v, &mut l.k_scale, &mut l.v_scale)?;
        }
        for l in &mut self.sliding {
            get_kv(&mut r, l.kv_heads, l.window, pos.min(l.window), &mut l.k, &mut l.v, &mut l.k_scale, &mut l.v_scale)?;
        }
        for c in &mut self.conv {
            r.f32(&mut c[..CONV_HISTORY * self.hidden])?;
        }
        Ok(r.0)
    }
}

/// Make room for `len <= max` positions, preserving the first `keep`.
pub(crate) fn grow_kv(kv: &mut FullKvLayer, len: usize, keep: usize, max: usize) {
    let mut cap = kv.cap;
    while cap < len {
        cap += cap.min(LINEAR_CTX);
    }
    if cap > kv.cap {
        kv.resize(cap.min(max), keep);
    }
}

fn i8_bytes(v: &[i8]) -> &[u8] {
    // SAFETY: same size, alignment and validity.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), v.len()) }
}

fn put_f32(out: &mut Vec<u8>, v: &[f32]) {
    out.extend(v.iter().flat_map(|x| x.to_le_bytes()));
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn put_kv(out: &mut Vec<u8>, heads: usize, cap: usize, n: usize, k: &[i8], v: &[i8], ks: &[f32], vs: &[f32]) {
    for h in 0..heads {
        let (s, d) = (h * cap, h * cap * HEAD_DIM);
        out.extend_from_slice(i8_bytes(&k[d..d + n * HEAD_DIM]));
        out.extend_from_slice(i8_bytes(&v[d..d + n * HEAD_DIM]));
        put_f32(out, &ks[s..s + n]);
        put_f32(out, &vs[s..s + n]);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn get_kv(
    r: &mut Reader,
    heads: usize,
    cap: usize,
    n: usize,
    k: &mut [i8],
    v: &mut [i8],
    ks: &mut [f32],
    vs: &mut [f32],
) -> Res<()> {
    for h in 0..heads {
        let (s, d) = (h * cap, h * cap * HEAD_DIM);
        for dst in [&mut *k, &mut *v] {
            let src = r.take(n * HEAD_DIM)?;
            dst[d..d + n * HEAD_DIM].iter_mut().zip(src).for_each(|(o, &b)| *o = b as i8);
        }
        r.f32(&mut ks[s..s + n])?;
        r.f32(&mut vs[s..s + n])?;
    }
    Ok(())
}

/// Bounds-checked little-endian reads.
pub(crate) struct Reader<'a>(pub &'a [u8]);

impl<'a> Reader<'a> {
    pub fn take(&mut self, n: usize) -> Res<&'a [u8]> {
        let (head, rest) = self.0.split_at_checked(n).ok_or("truncated sequence state")?;
        self.0 = rest;
        Ok(head)
    }

    pub fn u32(&mut self) -> Res<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    pub fn f32(&mut self, out: &mut [f32]) -> Res<()> {
        let src = self.take(out.len() * 4)?;
        out.iter_mut().zip(src.chunks_exact(4)).for_each(|(o, c)| *o = f32::from_le_bytes(c.try_into().unwrap()));
        Ok(())
    }
}
