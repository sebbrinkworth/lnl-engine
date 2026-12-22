//! A smaller LM head for the drafter.
//!
//! It covers the most frequent tokens of a corpus. Rare tokens the sequence has
//! already used are likely to recur, so up to 256 of them are scored exactly
//! next to the head's candidates.

use std::io;
use std::path::Path;

use npu4_backend::{LinearBackend, LmHead, Res};
use npu4_core::nnpu_format::{NnpuFile, TensorDesc, TensorKind, HEADER_SIZE};
use npu4_spec::dflash2::{OutOfHeadTail, BLOCK};

const MAGIC: &[u8; 8] = b"DF2LMI4\0";
/// The rotation of the rows is seeded by this name.
const TENSOR: &str = "output.weight";

pub struct DraftHead {
    pub head: LmHead,
    pub tail: OutOfHeadTail,
}

/// The file's row order, `[vocab]` tokens by falling frequency, precedes the
/// I4 rows of the most frequent ones and their scales.
fn parse(b: &[u8]) -> io::Result<TensorDesc> {
    let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let u64_at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
    let [version, header, rows, cols, kind, kind_word, stride, vocab] = [8, 12, 16, 20, 32, 36, 40, 52].map(u32_at);
    let [order, order_len, data, data_len, scales, scales_len] = [56, 64, 72, 80, 88, 96].map(u64_at);
    let order_semantics = u32_at(112);
    let bad = |what: &str| io::Error::new(io::ErrorKind::InvalidData, format!("draft head: {what}"));
    if b[..8] != MAGIC[..] || (version, header as usize, order as usize) != (1, HEADER_SIZE, HEADER_SIZE) {
        return Err(bad("unknown format"));
    }
    if rows == 0 || cols == 0 || rows > vocab || order_len != vocab as u64 * 4 || order_semantics != 1 {
        return Err(bad("bad shape"));
    }
    let mut desc = TensorDesc::new(TENSOR, TensorKind::KG_I4, rows, cols, 1);
    let lengths = (desc.row_stride() as u32, desc.data_len, desc.scale_len);
    if (kind, kind_word) != (3, 0x8000_0003) || (stride, data_len, scales_len) != lengths {
        return Err(bad("not a rotated I4 matrix"));
    }
    desc.data_off = data;
    desc.scale_off = scales;
    desc.h64_signed = true;
    Ok(desc)
}

impl DraftHead {
    pub fn load(path: &Path, linear: &mut dyn LinearBackend, hidden: usize, vocab: usize) -> Res<Self> {
        let file = NnpuFile::open_with(path, |b| parse(b).map(|d| vec![d])).map_err(|e| format!("open {}: {e}", path.display()))?;
        let desc = &file.tensors()[0];
        let order = file.as_bytes().get(HEADER_SIZE..HEADER_SIZE + vocab * 4).ok_or("draft head: truncated")?;
        let rows = desc.rows as usize;
        if desc.cols as usize != hidden || desc.data_off as usize != HEADER_SIZE + order.len() || rows > vocab {
            return Err(format!("draft head is made for hidden size {}, not {hidden}, or for another vocabulary", desc.cols));
        }
        let mut tokens: Vec<u32> = order.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let mut seen = vec![false; vocab];
        if tokens.iter().any(|&t| seen.get_mut(t as usize).is_none_or(|s| std::mem::replace(s, true))) {
            return Err("draft head: its order is not a permutation of the vocabulary".into());
        }
        tokens.truncate(rows);
        let tail = OutOfHeadTail::new(vocab, &tokens);
        let head = LmHead::load(linear, &file, TENSOR, hidden, rows, 1, &[BLOCK])?.with_shortlist(tokens)?;
        Ok(Self { head, tail })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use npu4_backend::testkit::noise;
    use npu4_backend::HostLinear;

    fn file(vocab: u32, rows: u32, cols: u32) -> Vec<u8> {
        let stride = TensorKind::KG_I4.row_bytes(cols as usize) as u32;
        let mut b = vec![0u8; HEADER_SIZE];
        b[..8].copy_from_slice(MAGIC);
        for (at, v) in [(8, 1), (12, 4096), (16, rows), (20, cols), (32, 3), (36, 0x8000_0003), (40, stride), (52, vocab), (112, 1)] {
            b[at..at + 4].copy_from_slice(&v.to_le_bytes());
        }
        let data = 4096 + vocab as u64 * 4;
        let data_len = (rows * stride) as u64;
        for (at, v) in [(56, 4096), (64, vocab as u64 * 4), (72, data), (80, data_len), (88, data + data_len), (96, rows as u64 * 4)] {
            b[at..at + 8].copy_from_slice(&v.to_le_bytes());
        }
        b.extend((0..vocab).rev().flat_map(u32::to_le_bytes));
        b.extend((0..rows * stride).map(|i| i as u8));
        b.extend(noise(rows as usize, 3).iter().flat_map(|v| v.to_le_bytes()));
        b
    }

    #[test]
    fn loads_only_consistent_files() {
        let path = std::env::temp_dir().join(format!("lnl-draft-head-{}", std::process::id()));
        let load = |b: &[u8], hidden, vocab| {
            std::fs::write(&path, b).unwrap();
            DraftHead::load(&path, &mut HostLinear::new(), hidden, vocab)
        };
        let good = file(256, 64, 128);
        let head = load(&good, 128, 256).unwrap();
        assert!(head.tail.in_head(255) && !head.tail.in_head(0));
        assert!(load(&good, 64, 256).is_err());
        assert!(load(&good, 128, 200).is_err());
        assert!(load(&good[..good.len() - 1], 128, 256).is_err());
        for at in [0, 16, 36, 72, 4096] {
            let mut b = good.clone();
            b[at] ^= 1;
            assert!(load(&b, 128, 256).is_err(), "byte {at}");
        }
        std::fs::remove_file(&path).unwrap();
    }
}
