//! Byte-level BPE tokenizer for LFM3's `tokenizer.json`.
//!
//! Added tokens are split off first (leftmost, longest), the rest goes through
//! the LFM3 pre-tokenizer pattern and rank-ordered merges.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::path::Path;
use std::sync::Mutex;

use npu4_backend::{Res, TokenCodec};
use npu4_core::json::{parse, JsonValue};

use crate::unicode::{LETTER, NUMBER, SPACE};

/// Pieces longer than this are not cached.
const CACHE_PIECE: usize = 48;
const CACHE_ENTRIES: usize = 1 << 16;

pub struct Tokenizer {
    /// Bytes of every id; empty if unassigned.
    bytes: Vec<Box<[u8]>>,
    added: HashMap<String, u32>,
    /// Added tokens by first byte, longest first.
    added_by_first: HashMap<u8, Vec<(String, u32)>>,
    /// Pair of ids to merge rank and merged id.
    merges: HashMap<(u32, u32), (u32, u32)>,
    byte_ids: [u32; 256],
    /// Whole pieces that are tokens even if no merge sequence builds them.
    whole: Option<HashMap<Box<[u8]>, u32>>,
    cache: Mutex<HashMap<String, Vec<u32>>>,
    vocab_len: usize,
}

/// GPT-2's printable stand-ins for all 256 byte values.
fn byte_chars() -> [char; 256] {
    let mut next = 256u32;
    std::array::from_fn(|b| {
        if matches!(b, 0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff) {
            return b as u8 as char;
        }
        next += 1;
        char::from_u32(next - 1).expect("below the surrogates")
    })
}

impl Tokenizer {
    /// `vocab_len` is the number of ids the model can emit.
    pub fn load(path: &Path, vocab_len: usize) -> Res<Self> {
        let data = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        Self::from_json(&parse(&data)?, vocab_len).map_err(|e| format!("{}: {e}", path.display()))
    }

    pub fn from_json(root: &JsonValue, vocab_len: usize) -> Res<Self> {
        let model = root.get("model").ok_or("missing model")?;
        let vocab = model.get("vocab").and_then(|v| v.as_obj()).ok_or("missing vocab")?;
        let merge_list = model.get("merges").and_then(|v| v.as_arr()).ok_or("missing merges")?;
        let added_list = root.get("added_tokens").and_then(|v| v.as_arr()).unwrap_or(&[]);

        let chars = byte_chars();
        let to_byte: HashMap<char, u8> = chars.iter().zip(0..=255).map(|(&c, b)| (c, b)).collect();
        let decode = |s: &str| -> Res<Box<[u8]>> {
            s.chars().map(|c| to_byte.get(&c).copied().ok_or_else(|| format!("bad vocabulary entry {s:?}"))).collect()
        };
        let id_of = |v: Option<&JsonValue>| -> Res<u32> {
            let id = v.and_then(|v| v.as_i64()).filter(|&id| (0..vocab_len as i64).contains(&id));
            id.map(|id| id as u32).ok_or_else(|| format!("token id outside 0..{vocab_len}"))
        };
        let mut bytes = vec![Box::<[u8]>::default(); vocab_len];
        let mut ids: HashMap<&str, u32> = HashMap::with_capacity(vocab.len());
        for (text, id) in vocab {
            let id = id_of(Some(id))?;
            ids.insert(text, id);
            bytes[id as usize] = decode(text)?;
        }
        let find = |s: &str| ids.get(s).copied().ok_or_else(|| format!("{s:?} is not in the vocabulary"));
        let mut byte_ids = [0; 256];
        for (id, c) in byte_ids.iter_mut().zip(chars) {
            *id = find(&c.to_string())?;
        }
        let mut merges = HashMap::with_capacity(merge_list.len());
        for (rank, m) in (0u32..).zip(merge_list) {
            let (a, b) = match m {
                JsonValue::String(s) => s.split_once(' ').ok_or("bad merge")?,
                JsonValue::Array(pair) if pair.len() == 2 => (pair[0].as_str().unwrap_or(""), pair[1].as_str().unwrap_or("")),
                _ => return Err("bad merge".into()),
            };
            merges.insert((find(a)?, find(b)?), (rank, find(&format!("{a}{b}"))?));
        }
        let whole = model.get("ignore_merges").and_then(|v| v.as_bool()).unwrap_or(false);
        let whole = whole.then(|| ids.values().map(|&id| (bytes[id as usize].clone(), id)).collect());

        let mut added = HashMap::new();
        let mut added_by_first: HashMap<u8, Vec<(String, u32)>> = HashMap::new();
        for t in added_list {
            let text = t.get("content").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).ok_or("bad added token")?;
            let id = id_of(t.get("id"))?;
            bytes[id as usize] = text.as_bytes().into();
            added.insert(text.to_string(), id);
            added_by_first.entry(text.as_bytes()[0]).or_default().push((text.to_string(), id));
        }
        for list in added_by_first.values_mut() {
            list.sort_by_key(|(t, _)| Reverse(t.len()));
        }
        Ok(Self { bytes, added, added_by_first, merges, byte_ids, whole, cache: Mutex::default(), vocab_len })
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut out = Vec::new();
        for &id in ids {
            self.token_bytes(id, &mut out);
        }
        String::from_utf8_lossy(&out).into_owned()
    }

    fn added_at(&self, rest: &str) -> Option<(usize, u32)> {
        let list = self.added_by_first.get(rest.as_bytes().first()?)?;
        list.iter().find(|(t, _)| rest.starts_with(t.as_str())).map(|(t, id)| (t.len(), *id))
    }

    fn piece(&self, piece: &str, out: &mut Vec<u32>) {
        if let Some(&id) = self.whole.as_ref().and_then(|w| w.get(piece.as_bytes())) {
            return out.push(id);
        }
        if piece.len() > CACHE_PIECE {
            return out.extend(self.merge(piece.as_bytes()));
        }
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ids) = cache.get(piece) {
            return out.extend_from_slice(ids);
        }
        let ids = self.merge(piece.as_bytes());
        out.extend_from_slice(&ids);
        if cache.len() >= CACHE_ENTRIES {
            cache.clear();
        }
        cache.insert(piece.to_string(), ids);
    }

    /// Apply merges lowest rank first, leftmost on ties. A heap keeps long runs
    /// without word breaks, such as base64, from taking quadratic time.
    fn merge(&self, bytes: &[u8]) -> Vec<u32> {
        const GONE: u32 = u32::MAX;
        let n = bytes.len();
        let mut ids: Vec<u32> = bytes.iter().map(|&b| self.byte_ids[b as usize]).collect();
        let mut next: Vec<usize> = (1..=n).collect();
        let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let mut heap = BinaryHeap::new();
        let pair = |ids: &[u32], a: usize, b: usize| -> Option<Reverse<(u32, usize, usize, u32, u32)>> {
            if a >= n || b >= n {
                return None;
            }
            self.merges.get(&(ids[a], ids[b])).map(|&(rank, _)| Reverse((rank, a, b, ids[a], ids[b])))
        };
        heap.extend((1..n).filter_map(|b| pair(&ids, b - 1, b)));
        while let Some(Reverse((_, a, b, x, y))) = heap.pop() {
            // Skip pairs that changed since they were queued.
            if ids[a] != x || ids[b] != y || next[a] != b {
                continue;
            }
            ids[a] = self.merges[&(x, y)].1;
            ids[b] = GONE;
            next[a] = next[b];
            if next[a] < n {
                prev[next[a]] = a;
            }
            heap.extend(pair(&ids, prev[a], a));
            heap.extend(pair(&ids, a, next[a]));
        }
        ids.retain(|&id| id != GONE);
        ids
    }
}

impl TokenCodec for Tokenizer {
    fn vocab_len(&self) -> usize {
        self.vocab_len
    }

    fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        let mut from = 0;
        let mut at = 0;
        while at < text.len() {
            if let Some((len, id)) = self.added_at(&text[at..]) {
                pretokenize(&text[from..at]).iter().for_each(|p| self.piece(p, &mut ids));
                ids.push(id);
                at += len;
                from = at;
            } else {
                at += text[at..].chars().next().map_or(1, char::len_utf8);
            }
        }
        pretokenize(&text[from..]).iter().for_each(|p| self.piece(p, &mut ids));
        ids
    }

    fn token_bytes(&self, id: u32, out: &mut Vec<u8>) -> bool {
        let bytes = self.bytes.get(id as usize).map_or(&[][..], |b| b);
        out.extend_from_slice(bytes);
        !bytes.is_empty()
    }

    fn special_id(&self, token: &str) -> Option<u32> {
        self.added.get(token).copied()
    }
}

fn within(c: char, table: &[(u32, u32)]) -> bool {
    let c = c as u32;
    table.get(table.partition_point(|r| r.1 < c)).is_some_and(|r| r.0 <= c)
}

fn is_letter(c: char) -> bool {
    if c.is_ascii() { c.is_ascii_alphabetic() } else { within(c, LETTER) }
}

fn is_number(c: char) -> bool {
    if c.is_ascii() { c.is_ascii_digit() } else { within(c, NUMBER) }
}

fn is_space(c: char) -> bool {
    within(c, SPACE)
}

/// Split by the pattern in `tokenizer.json`:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|`
/// ` ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
fn pretokenize(text: &str) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let at = |i: usize| chars.get(i).map(|c| c.1);
    let is = |i: usize, f: fn(char) -> bool| at(i).is_some_and(f);
    let run = |mut i: usize, f: fn(char) -> bool| {
        while is(i, f) {
            i += 1;
        }
        i
    };
    let newline: fn(char) -> bool = |c| matches!(c, '\r' | '\n');
    let symbol: fn(char) -> bool = |c| !is_space(c) && !is_letter(c) && !is_number(c);
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < n {
        let c = chars[pos].1;
        let lower = |i: usize| at(i).map(|c| c.to_ascii_lowercase());
        let end = if c == '\'' && matches!((lower(pos + 1), lower(pos + 2)), (Some('r' | 'v'), Some('e')) | (Some('l'), Some('l'))) {
            pos + 3
        } else if c == '\'' && matches!(lower(pos + 1), Some('s' | 't' | 'm' | 'd')) {
            pos + 2
        } else if is_letter(c) || !newline(c) && !is_number(c) && is(pos + 1, is_letter) {
            run(pos + 1, is_letter)
        } else if is_number(c) {
            run(pos, is_number).min(pos + 3)
        } else if symbol(c) || c == ' ' && is(pos + 1, symbol) {
            run(run(pos + 1, symbol), newline)
        } else {
            // White space: through its last newline if it has one, else all but
            // the last character when text follows.
            let end = run(pos, is_space);
            match (pos..end).rev().find(|&i| newline(chars[i].1)) {
                Some(i) => i + 1,
                None if end < n && end - pos >= 2 => end - 1,
                None => end,
            }
        };
        let byte = |i: usize| chars.get(i).map_or(text.len(), |c| c.0);
        out.push(&text[byte(pos)..byte(end)]);
        pos = end;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pretokenizer_follows_the_pattern() {
        for (text, want) in [
            ("I'm don'T we'Re", &["I", "'m", " don", "'T", " we", "'Re"][..]),
            ("a  b\t c", &["a", " ", " b", "\t", " c"]),
            ("12345 x", &["123", "45", " x"]),
            ("hi!?\n\n  foo", &["hi", "!?\n\n", " ", " foo"]),
            (" \n \n x", &[" \n \n", " x"]),
            ("end  ", &["end", "  "]),
            ("\u{4f60}\u{597d}, \u{e9}t\u{e9}", &["\u{4f60}\u{597d}", ",", " \u{e9}t\u{e9}"]),
            ("'x '", &["'x", " '"]),
            ("", &[]),
        ] {
            assert_eq!(pretokenize(text), want, "{text:?}");
        }
    }

    fn tiny() -> Tokenizer {
        let chars = byte_chars();
        let mut vocab: Vec<String> = chars.iter().map(|c| c.to_string()).collect();
        vocab.extend(["ab", "bc", "abc", "aa", "aaaa", "zz"].map(String::from));
        let entry = |(i, t): (usize, &String)| (t.clone(), JsonValue::Number(i as f64));
        let strings = |v: &[&str]| JsonValue::Array(v.iter().map(|s| JsonValue::String(s.to_string())).collect());
        let object = |f: Vec<(&str, JsonValue)>| JsonValue::Object(f.into_iter().map(|(k, v)| (k.to_string(), v)).collect());
        let added = |id: f64, s: &str| object(vec![("id", JsonValue::Number(id)), ("content", JsonValue::String(s.into()))]);
        let model = object(vec![
            ("vocab", JsonValue::Object(vocab.iter().enumerate().map(entry).collect())),
            ("merges", strings(&["b c", "a b", "a a", "aa aa", "a bc"])),
            ("ignore_merges", JsonValue::Bool(true)),
        ]);
        let root = object(vec![("model", model), ("added_tokens", JsonValue::Array(vec![added(270.0, "<|x|>"), added(271.0, "<|x|>y")]))]);
        Tokenizer::from_json(&root, 300).unwrap()
    }

    #[test]
    fn merges_by_rank_and_splits_added_tokens() {
        let t = tiny();
        let texts = |s: &str| t.encode(s).iter().map(|&i| t.decode(&[i])).collect::<Vec<_>>();
        assert_eq!(texts("zabc"), ["z", "abc"]);
        assert_eq!(texts("aaaaa"), ["aaaa", "a"]);
        assert_eq!(texts("zz zz"), ["zz", " ", "z", "z"], "only whole pieces skip the merges");
        assert_eq!(texts("ab<|x|>yb<|x|>"), ["ab", "<|x|>y", "b", "<|x|>"]);
        let mut out = Vec::new();
        assert!(!t.token_bytes(299, &mut out) && !t.token_bytes(5000, &mut out) && out.is_empty());
        assert_eq!((t.special_id("<|x|>"), t.special_id("ab")), (Some(270), None));
        let text = "\u{1f600} caf\u{e9}\r\n\0";
        assert_eq!(t.decode(&t.encode(text)), text);
        // Would take minutes with a quadratic merge loop.
        assert_eq!(t.encode(&"a".repeat(400_000)).len(), 100_000);
    }

    #[test]
    #[ignore = "needs the path of the LFM3-VL-2B tokenizer.json in LNL_LFM3_TOKENIZER"]
    fn golden_ids_of_the_real_vocabulary() {
        let Some(path) = std::env::var_os("LNL_LFM3_TOKENIZER") else { panic!("set LNL_LFM3_TOKENIZER") };
        let t = Tokenizer::load(Path::new(&path), 128_000).unwrap();
        let ids = [124894, 597, 5205, 302, 3980, 355];
        assert_eq!(t.encode("<|startoftext|>The capital of France is"), ids);
        assert_eq!(t.decode(&ids), "<|startoftext|>The capital of France is");
        assert_eq!(
            t.encode("I'm don't we're they'll 123456 7.5 hello, world!\n\n  foo\tbar"),
            [49, 5716, 1507, 1400, 522, 4143, 685, 5515, 229, 9792, 25677, 229, 31, 22, 29, 63532, 20, 1530, 65653, 229, 54807, 206, 2451]
        );
        assert_eq!(t.encode("Hello, world!"), [35808, 20, 1530, 9]);
        assert_eq!(t.special_id("<tool_call>"), Some(125_019));
    }
}
