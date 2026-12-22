//! In-memory prefix cache: serialised model states of recent prompts.

use std::time::{SystemTime, UNIX_EPOCH};

use crate::metrics::SlotMetrics;

#[derive(Clone, Default)]
pub struct Slot {
    pub key: Vec<u32>,
    pub state: Vec<u8>,
    /// Logits after the last token of `key`.
    pub logits: Vec<f32>,
    /// A prefix common to several prompts, kept when one of them continues it.
    pub shared: bool,
    /// The prompt of a user turn whose reasoning later turns drop: they
    /// continue here, and not from the tool calls made in between.
    pub base: bool,
    hits: u64,
    evictions: u64,
    last_used_ms: u64,
    clock: u64,
}

impl Slot {
    pub fn new(key: Vec<u32>, state: Vec<u8>, logits: Vec<f32>) -> Self {
        Self { key, state, logits, ..Default::default() }
    }

    fn bytes(&self) -> usize {
        self.state.len() + self.logits.len() * 4 + self.key.len() * 4
    }
}

pub struct SlotCache {
    slots: Vec<Option<Slot>>,
    budget_bytes: usize,
    clock: u64,
}

fn common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

impl SlotCache {
    pub fn new(slots: usize, budget_bytes: usize) -> Self {
        Self { slots: vec![None; slots], budget_bytes, clock: 0 }
    }

    pub fn get(&self, index: usize) -> Option<&Slot> {
        self.slots.get(index)?.as_ref()
    }

    pub fn get_mut(&mut self, index: usize) -> Option<&mut Slot> {
        self.slots.get_mut(index)?.as_mut()
    }

    /// Slot holding the longest prefix of `key`, and its length.
    pub fn find(&self, key: &[u32]) -> Option<(usize, usize)> {
        let hit = |s: &Slot| key.starts_with(&s.key) && (s.key.len() < key.len() || !s.logits.is_empty());
        let hits = self.slots.iter().enumerate().filter_map(|(i, s)| s.as_ref().filter(|s| hit(s)).map(|s| (i, s)));
        hits.max_by_key(|(_, s)| s.key.len()).map(|(i, s)| (i, s.key.len()))
    }

    /// Longest prefix `key` shares with any stored prompt.
    pub fn longest_common_prefix(&self, key: &[u32]) -> usize {
        self.slots.iter().flatten().map(|s| common_prefix(&s.key, key)).max().unwrap_or(0)
    }

    /// Count a hit and mark the slot as recently used.
    pub fn touch(&mut self, index: usize) {
        self.clock += 1;
        if let Some(Some(s)) = self.slots.get_mut(index) {
            s.hits += 1;
            s.clock = self.clock;
            s.last_used_ms = now_ms();
        }
    }

    /// Mark the base slot `key` continues as the most recently used one.
    pub fn refresh_base(&mut self, key: &[u32]) {
        let bases = self.slots.iter_mut().flatten().filter(|s| s.base && key.starts_with(&s.key));
        if let Some(s) = bases.max_by_key(|s| s.key.len()) {
            self.clock += 1;
            s.clock = self.clock;
            s.last_used_ms = now_ms();
        }
    }

    /// Store a slot: in place of `replace`, else in a free one, else in the
    /// least recently used one. The new slot itself is never evicted by the
    /// budget. Returns its index.
    pub fn store(&mut self, replace: Option<usize>, mut slot: Slot) -> Option<usize> {
        if self.slots.is_empty() {
            return None;
        }
        self.clock += 1;
        slot.clock = self.clock;
        slot.last_used_ms = now_ms();
        let same = self.slots.iter().position(|s| s.as_ref().is_some_and(|s| s.key == slot.key));
        let index = same.or(replace).filter(|&i| i < self.slots.len()).unwrap_or_else(|| {
            let age = |i: &usize| self.slots[*i].as_ref().map_or(0, |s| s.clock);
            (0..self.slots.len()).min_by_key(age).unwrap_or(0)
        });
        if let Some(old) = self.slots[index].take() {
            let extended = slot.key.starts_with(&old.key);
            slot.hits = if extended { old.hits } else { 0 };
            slot.evictions = old.evictions + u64::from(!extended);
        }
        self.slots[index] = Some(slot);
        while self.bytes() > self.budget_bytes {
            let others = self.slots.iter().enumerate().filter(|(i, _)| *i != index);
            let oldest = others.filter_map(|(i, s)| s.as_ref().map(|s| (s.clock, i))).min();
            let Some((_, i)) = oldest else { break };
            self.slots[i] = None;
        }
        Some(index)
    }

    pub fn bytes(&self) -> usize {
        self.slots.iter().flatten().map(Slot::bytes).sum()
    }

    pub fn metrics(&self) -> Vec<SlotMetrics> {
        let row = |(id, s): (usize, &Option<Slot>)| match s {
            Some(s) => SlotMetrics {
                id,
                tokens: s.key.len(),
                hits: s.hits,
                evictions: s.evictions,
                state_mb: s.bytes() as f64 / 1e6,
                last_used_ms: s.last_used_ms,
            },
            None => SlotMetrics { id, ..Default::default() },
        };
        self.slots.iter().enumerate().map(row).collect()
    }
}

pub(crate) fn now_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slot(key: &[u32]) -> Slot {
        Slot::new(key.to_vec(), vec![0; 100], vec![0.5])
    }

    #[test]
    fn prefix_cache_matches_exact_prefix_and_evicts_lru() {
        let mut c = SlotCache::new(2, 1 << 20);
        assert_eq!(c.store(None, slot(&[1, 2, 3])), Some(0));
        assert_eq!(c.store(None, slot(&[1, 2, 4])), Some(1));
        assert_eq!(c.find(&[1, 2, 3, 9]), Some((0, 3)));
        assert_eq!(c.find(&[1, 2, 4, 9]), Some((1, 3)));
        assert_eq!(c.find(&[1, 2, 4]), Some((1, 3)));
        assert_eq!(c.find(&[1, 2]), None);
        assert_eq!(c.longest_common_prefix(&[1, 2, 9]), 2);
        c.touch(0);
        // Reusing a slot for a longer prompt keeps its hit count.
        assert_eq!(c.store(Some(0), slot(&[1, 2, 3, 9])), Some(0));
        assert_eq!(c.metrics()[0].hits, 1);
        assert_eq!(c.find(&[1, 2, 3, 9, 10]), Some((0, 4)));
        // Least recently used goes first.
        assert_eq!(c.store(None, slot(&[7])), Some(1));
        assert_eq!((c.metrics()[1].hits, c.metrics()[1].evictions), (0, 1));
        // The budget never drops the slot just stored.
        c.budget_bytes = 1;
        assert_eq!(c.store(None, slot(&[8])), Some(0));
        assert!(c.get(0).is_some() && c.get(1).is_none());
    }

    #[test]
    fn full_match_needs_logits_and_zero_slots_work() {
        let mut c = SlotCache::new(1, 1 << 20);
        c.store(None, Slot::new(vec![1, 2], vec![0], Vec::new()));
        assert_eq!(c.find(&[1, 2]), None);
        assert_eq!(c.find(&[1, 2, 3]), Some((0, 2)));
        let mut none = SlotCache::new(0, 1 << 20);
        assert_eq!(none.store(None, slot(&[1])), None);
        assert_eq!(none.find(&[1]), None);
    }
}
