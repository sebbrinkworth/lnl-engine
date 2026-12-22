//! Prompt-lookup drafting: when the last few tokens already occurred earlier,
//! propose whatever followed them then. No model weights, O(1) per token.

const TABLE_BITS: usize = 20;
const TABLE_SIZE: usize = 1 << TABLE_BITS;
const TABLE_MASK: usize = TABLE_SIZE - 1;
const MIN_N: usize = 3;
const MAX_N: usize = 8;
const PROBE: usize = 4;

#[derive(Clone, Copy, Default)]
struct Slot {
    key: u64,
    pos: u32,
    used: bool,
}

#[inline]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn ngram_key(tokens: &[u32], start: usize, n: usize) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ (n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    for i in 0..n {
        h ^= tokens[start + i] as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    mix64(h)
}

/// Result of a suffix query.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LookupResult {
    /// Exact suffix n-gram match length (3..=8), or 0 when no match.
    pub match_len: usize,
    /// Continuation tokens, up to the requested maximum.
    pub tokens: Vec<u32>,
}

/// Open-addressed n-gram table over an append-only token history. Every n-gram
/// (n = 3..=8) maps to its most recent occurrence that has a continuation.
struct NgramIndex {
    table: Vec<Slot>,
    history: Vec<u32>,
    /// Next end index (inclusive) to insert; an occurrence ending at `e` is
    /// only useful once token `e + 1` is known.
    next_end: usize,
}

impl NgramIndex {
    fn new() -> Self {
        Self { table: vec![Slot::default(); TABLE_SIZE], history: Vec::new(), next_end: 0 }
    }

    fn clear(&mut self) {
        self.table.fill(Slot::default());
        self.history.clear();
        self.next_end = 0;
    }

    fn append(&mut self, tokens: &[u32]) {
        self.history.extend_from_slice(tokens);
        while self.next_end + 2 <= self.history.len() {
            self.insert(self.next_end);
            self.next_end += 1;
        }
    }

    /// Drop everything but the newest `keep` tokens and reindex.
    fn truncate_front(&mut self, keep: usize) {
        let tail = self.history.split_off(self.history.len().saturating_sub(keep));
        self.clear();
        self.append(&tail);
    }

    fn insert(&mut self, end: usize) {
        let len = end + 1;
        for n in MIN_N..=MAX_N.min(len) {
            let key = ngram_key(&self.history, len - n, n);
            let h = key as usize & TABLE_MASK;
            // Without a free or matching slot, evict the direct-mapped one.
            let idx = (0..PROBE)
                .map(|p| (h + p) & TABLE_MASK)
                .find(|&i| !self.table[i].used || self.table[i].key == key)
                .unwrap_or(h);
            self.table[idx] = Slot { key, pos: end as u32, used: true };
        }
    }

    /// Longest suffix of `query` present in the history, with continuation.
    fn lookup(&self, query: &[u32], max_draft: usize) -> LookupResult {
        if max_draft == 0 || query.len() <= MIN_N {
            return LookupResult::default();
        }
        for n in (MIN_N..=MAX_N.min(query.len())).rev() {
            let suffix = &query[query.len() - n..];
            let key = ngram_key(suffix, 0, n);
            let h = key as usize & TABLE_MASK;
            for p in 0..PROBE {
                let slot = &self.table[(h + p) & TABLE_MASK];
                if !slot.used {
                    break;
                }
                // Keys can collide: compare the actual tokens.
                let next = slot.pos as usize + 1;
                if slot.key == key && next >= n && self.history[next - n..next] == *suffix {
                    let end = self.history.len().min(next + max_draft);
                    return LookupResult { match_len: n, tokens: self.history[next..end].to_vec() };
                }
            }
        }
        LookupResult::default()
    }
}

/// Suffix matcher over one request's growing token history.
pub struct SuffixMatcher {
    index: NgramIndex,
}

impl Default for SuffixMatcher {
    fn default() -> Self {
        Self::new()
    }
}

impl SuffixMatcher {
    pub fn new() -> Self {
        Self { index: NgramIndex::new() }
    }

    pub fn reset(&mut self) {
        self.index.clear();
    }

    /// Index `tokens` (normally the previous history plus a few new tokens;
    /// anything else triggers a rebuild) and look up its longest suffix.
    pub fn lookup(&mut self, tokens: &[u32], max_draft: usize) -> LookupResult {
        let known = self.index.history.len();
        if tokens.len() >= known && tokens[..known] == self.index.history[..] {
            self.index.append(&tokens[known..]);
        } else {
            self.index.clear();
            self.index.append(tokens);
        }
        self.index.lookup(tokens, max_draft)
    }
}

/// Bounded token history shared by all requests, so tool-call boilerplate, file
/// paths and code idioms from earlier requests can seed drafts.
pub struct GlobalSuffixIndex {
    index: NgramIndex,
    max_tokens: usize,
}

impl Default for GlobalSuffixIndex {
    fn default() -> Self {
        Self::new(Self::DEFAULT_MAX_TOKENS)
    }
}

impl GlobalSuffixIndex {
    pub const DEFAULT_MAX_TOKENS: usize = 65_536;

    pub fn new(max_tokens: usize) -> Self {
        Self { index: NgramIndex::new(), max_tokens: max_tokens.max(2) }
    }

    pub fn len(&self) -> usize {
        self.index.history.len()
    }

    pub fn is_empty(&self) -> bool {
        self.index.history.is_empty()
    }

    pub fn clear(&mut self) {
        self.index.clear();
    }

    /// Append a finished request. On overflow the oldest half of the budget is
    /// dropped at once, so reindexing stays rare.
    pub fn append(&mut self, tokens: &[u32]) {
        let keep = self.max_tokens / 2;
        if self.len() + tokens.len() > self.max_tokens {
            self.index.truncate_front(keep);
        }
        let tokens = &tokens[tokens.len().saturating_sub(self.max_tokens - self.len())..];
        self.index.append(tokens);
    }

    /// Longest suffix of `query` seen in any earlier request.
    pub fn lookup(&self, query: &[u32], max_draft: usize) -> LookupResult {
        self.index.lookup(query, max_draft)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matcher_finds_longest_suffix_continuation() {
        let mut m = SuffixMatcher::new();
        // Repeated snippet "1 2 3 4 5 6 7 8" followed by "9 10".
        let mut hist: Vec<u32> = vec![11, 12, 13, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        // Current suffix "1..8" at end; history already contains the full
        // 8-gram occurrence with 9,10 continuation.
        hist.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        let draft = m.lookup(&hist, 3).tokens;
        // Overlapping occurrence continuation: after 9,10 the repeated
        // pattern continues into the suffix start (1).
        assert_eq!(draft, vec![9, 10, 1]);
        let draft2 = m.lookup(&hist, 2).tokens;
        assert_eq!(draft2, vec![9, 10]);
    }

    #[test]
    fn matcher_incremental_matches_rebuild() {
        let seq: Vec<u32> = (0..40).map(|i| (i % 7) as u32).collect();
        let mut m = SuffixMatcher::new();
        let mut d1 = LookupResult::default();
        for end in 4..=seq.len() {
            d1 = m.lookup(&seq[..end], 3);
        }
        let mut fresh = SuffixMatcher::new();
        let d2 = fresh.lookup(&seq, 3);
        assert_eq!(d1, d2);
    }

    #[test]
    fn matcher_respects_max_draft_and_available() {
        let mut m = SuffixMatcher::new();
        let hist = vec![5, 6, 7, 5, 6, 7, 5, 6, 7];
        // For suffix 5,6,7 at end, the stored occurrence ending at index 5
        // has continuation [5,6,7] (available 3).
        let d = m.lookup(&hist, 2).tokens;
        assert_eq!(d.len(), 2);
        assert_eq!(d, vec![5, 6]);
    }

    #[test]
    fn global_suffix_index_cross_request_lookup_and_bound() {
        let mut idx = GlobalSuffixIndex::default();
        let prev = vec![14u32, 90, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15];
        idx.append(&prev);
        let query = vec![100, 1, 2, 3, 4, 5, 6, 7, 8];
        let r = idx.lookup(&query, 3);
        assert_eq!(r.match_len, 8);
        assert_eq!(r.tokens, vec![9, 10, 15]);
        // Rolling history stays bounded.
        let big: Vec<u32> = (0..idx.max_tokens + 10_000).map(|i| (i % 7919) as u32 + 100).collect();
        idx.append(&big);
        assert!(idx.len() <= idx.max_tokens);
        // Many medium appends must respect the bound too, and keep the newest.
        for chunk in big.chunks(idx.max_tokens / 2 + 77) {
            idx.append(chunk);
            assert!(idx.len() <= idx.max_tokens);
        }
        idx.append(&prev);
        assert_eq!(idx.lookup(&query, 3).tokens, vec![9, 10, 15]);
    }
}
