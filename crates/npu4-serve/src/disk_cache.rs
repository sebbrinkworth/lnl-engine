//! Persistent prefix cache: model state after a token prefix, one file each.
//!
//! The state is an opaque blob from [`ModelRuntime::save_state`]. Files are
//! read and written with `O_DIRECT` where the filesystem allows it, so a
//! multi-hundred-megabyte checkpoint does not evict the mmapped weights from
//! the page cache. Every file carries the model fingerprint, its exact token
//! prefix and a checksum over header and payload; anything that does not match
//! is ignored and removed.
//!
//! Layout, each section zero-padded to 4096 bytes:
//! header, tokens (`u32`), last-row logits (`f32`, optional), state.
//!
//! [`ModelRuntime::save_state`]: npu4_backend::ModelRuntime::save_state

use std::alloc::{alloc_zeroed, dealloc, handle_alloc_error, Layout};
use std::collections::{BTreeSet, HashMap};
use std::fs::{self, File, OpenOptions};
use std::io;
use std::os::unix::fs::{DirBuilderExt, FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

const PAGE: usize = 4096;
const BOUNCE: usize = 1 << 20;
const MAGIC: [u8; 8] = *b"LNLPFX\0\x01";
pub const DEFAULT_CAP_BYTES: u64 = 8 << 30;

/// 128-bit content-addressed prefix hash (two independent keyed 64-bit hashes).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PrefixHash {
    pub h1: u64,
    pub h2: u64,
}

#[inline(always)]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Keyed 128-bit hash of a token prefix: two independently seeded 64-bit lanes.
pub fn hash_prefix(fingerprint: u64, tokens: &[u32]) -> PrefixHash {
    let lane = |key: u64| {
        let mut h = PayloadHasher::seeded(fingerprint ^ key);
        h.update(u32_bytes(tokens));
        h.finish()
    };
    PrefixHash { h1: lane(0x243F_6A88_85A3_08D3), h2: lane(0x1319_8A2E_0370_7344) }
}

/// Streaming 64-bit checksum (xxh64-style unrolled multiply-xor over 32-byte
/// blocks). Fast enough to run at memory bandwidth on 80 MB payloads.
#[derive(Clone)]
pub struct PayloadHasher {
    lanes: [u64; 4],
    buf: [u8; 32],
    buf_len: usize,
    total: u64,
}

impl PayloadHasher {
    pub fn new() -> Self {
        Self {
            lanes: [
                0x9E37_79B1_85EB_CA87,
                0xC2B2_AE3D_27D4_EB4F,
                0x1656_67B1_9E37_79F9,
                0x27D4_EB2F_1656_67C5,
            ],
            buf: [0u8; 32],
            buf_len: 0,
            total: 0,
        }
    }

    /// A hasher whose every lane starts from `seed`.
    fn seeded(seed: u64) -> Self {
        let mut h = Self::new();
        for (i, lane) in h.lanes.iter_mut().enumerate() {
            *lane ^= splitmix64(seed.wrapping_add(i as u64));
        }
        h
    }

    pub fn update(&mut self, mut data: &[u8]) {
        if data.is_empty() {
            return;
        }
        self.total = self.total.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (32 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 32 {
                let blk = self.buf;
                Self::process_block(&mut self.lanes, &blk);
                self.buf_len = 0;
            }
        }
        while data.len() >= 32 {
            Self::process_block(&mut self.lanes, &data[..32]);
            data = &data[32..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    #[inline(always)]
    fn process_block(lanes: &mut [u64; 4], block: &[u8]) {
        const P1: u64 = 0x9E37_79B1_85EB_CA87;
        const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
        for i in 0..4 {
            let off = i * 8;
            let v = u64::from_le_bytes(block[off..off + 8].try_into().unwrap());
            lanes[i] = (lanes[i] ^ v)
                .wrapping_mul(P1)
                .rotate_left(31)
                .wrapping_mul(P2);
        }
    }

    pub fn finish(mut self) -> u64 {
        if self.buf_len > 0 {
            for b in &mut self.buf[self.buf_len..] {
                *b = 0;
            }
            let blk = self.buf;
            Self::process_block(&mut self.lanes, &blk);
        }
        let mut h = self.lanes[0]
            .rotate_left(1)
            .wrapping_add(self.lanes[1].rotate_left(7))
            .wrapping_add(self.lanes[2].rotate_left(12))
            .wrapping_add(self.lanes[3].rotate_left(18))
            ^ self.total.wrapping_mul(0x9E37_79B1_85EB_CA87);
        h = (h ^ (h >> 33)).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
        h = (h ^ (h >> 29)).wrapping_mul(0x1656_67B1_9E37_79F9);
        h ^ (h >> 32)
    }
}

impl Default for PayloadHasher {
    fn default() -> Self {
        Self::new()
    }
}

/// Identify a weight file by its size, a caller-chosen `salt` (state format,
/// model name) and 64 blocks sampled evenly across it, so two quantisations
/// with equal headers do not share checkpoints.
pub fn model_fingerprint(path: &Path, salt: &str) -> io::Result<u64> {
    let file = File::open(path)?;
    let size = file.metadata()?.len();
    let mut h = PayloadHasher::new();
    h.update(&size.to_le_bytes());
    h.update(salt.as_bytes());
    let mut block = [0u8; PAGE];
    let last = size.saturating_sub(PAGE as u64);
    for i in 0..64u64 {
        let n = (size.min(PAGE as u64)) as usize;
        file.read_exact_at(&mut block[..n], (last as u128 * i as u128 / 63) as u64)?;
        h.update(&block[..n]);
    }
    Ok(h.finish())
}

/// Page-aligned bounce buffer for `O_DIRECT`.
struct Bounce(*mut u8);

impl Bounce {
    const LAYOUT: Layout = match Layout::from_size_align(BOUNCE, PAGE) {
        Ok(l) => l,
        Err(_) => unreachable!(),
    };

    fn new() -> Self {
        // SAFETY: the layout has a non-zero size.
        let p = unsafe { alloc_zeroed(Self::LAYOUT) };
        if p.is_null() {
            handle_alloc_error(Self::LAYOUT);
        }
        Self(p)
    }

    fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: `BOUNCE` zero-initialised bytes owned by `self`.
        unsafe { std::slice::from_raw_parts_mut(self.0, BOUNCE) }
    }
}

impl Drop for Bounce {
    fn drop(&mut self) {
        // SAFETY: allocated in `new` with the same layout.
        unsafe { dealloc(self.0, Self::LAYOUT) }
    }
}

fn padded(n: usize) -> u64 {
    n.next_multiple_of(PAGE) as u64
}

/// Open with `O_DIRECT`, or through the page cache where that is unsupported.
fn open(options: &mut OpenOptions, path: &Path) -> io::Result<File> {
    match options.custom_flags(libc::O_DIRECT | libc::O_CLOEXEC).open(path) {
        Err(e) if matches!(e.raw_os_error(), Some(libc::EINVAL | libc::EOPNOTSUPP)) => {
            options.custom_flags(libc::O_CLOEXEC).open(path)
        }
        r => r,
    }
}

fn u32_bytes(v: &[u32]) -> &[u8] {
    // SAFETY: plain integers viewed as bytes.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

fn f32_bytes(v: &[f32]) -> &[u8] {
    // SAFETY: plain floats viewed as bytes.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

/// Header fields after the magic, in file order.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Header {
    fingerprint: u64,
    tokens: u64,
    logits: u64,
    state: u64,
}

impl Header {
    fn encode(&self, checksum: u64) -> [u8; 48] {
        let mut b = [0u8; 48];
        b[..8].copy_from_slice(&MAGIC);
        for (i, v) in [self.fingerprint, self.tokens, self.logits, self.state, checksum].into_iter().enumerate() {
            b[8 + 8 * i..16 + 8 * i].copy_from_slice(&v.to_le_bytes());
        }
        b
    }

    fn decode(b: &[u8]) -> Option<(Self, u64)> {
        let u = |i: usize| u64::from_le_bytes(b[8 + 8 * i..16 + 8 * i].try_into().unwrap());
        (b[..8] == MAGIC).then(|| (Self { fingerprint: u(0), tokens: u(1), logits: u(2), state: u(3) }, u(4)))
    }

    fn file_len(&self) -> Option<u64> {
        let pad = |n: u64| n.checked_next_multiple_of(PAGE as u64);
        [self.tokens.checked_mul(4)?, self.logits.checked_mul(4)?, self.state]
            .into_iter()
            .try_fold(PAGE as u64, |sum, n| sum.checked_add(pad(n)?))
    }

    fn hasher(&self) -> PayloadHasher {
        let mut h = PayloadHasher::new();
        h.update(&self.encode(0));
        h
    }
}

fn write_file(path: &Path, head: Header, sections: [&[u8]; 3]) -> io::Result<()> {
    let file = open(OpenOptions::new().write(true).create_new(true).mode(0o600), path)?;
    let mut bounce = Bounce::new();
    let mut hasher = head.hasher();
    let mut at = PAGE as u64;
    for section in sections {
        hasher.update(section);
        for chunk in section.chunks(BOUNCE) {
            let n = padded(chunk.len()) as usize;
            let buf = &mut bounce.bytes()[..n];
            buf[..chunk.len()].copy_from_slice(chunk);
            buf[chunk.len()..].fill(0);
            file.write_all_at(buf, at)?;
            at += n as u64;
        }
    }
    let buf = &mut bounce.bytes()[..PAGE];
    buf.fill(0);
    buf[..48].copy_from_slice(&head.encode(hasher.finish()));
    file.write_all_at(buf, 0)?;
    file.sync_data()
}

/// Read the checkpoint of `prefix`. `None` if the file is intact but holds
/// another prefix with the same hash and length.
fn read_file(path: &Path, fingerprint: u64, prefix: &[u32]) -> io::Result<Option<Checkpoint>> {
    let bad = |what: &str| io::Error::new(io::ErrorKind::InvalidData, what.to_string());
    let file = open(OpenOptions::new().read(true), path)?;
    let len = file.metadata()?.len();
    if len < PAGE as u64 {
        return Err(bad("truncated header"));
    }
    let mut bounce = Bounce::new();
    file.read_exact_at(&mut bounce.bytes()[..PAGE], 0)?;
    let (head, checksum) = Header::decode(&bounce.bytes()[..48]).ok_or_else(|| bad("unknown format"))?;
    if head.fingerprint != fingerprint || head.tokens != prefix.len() as u64 {
        return Err(bad("different model or prefix"));
    }
    // Also bounds every allocation below by the real file size.
    if head.file_len() != Some(len) {
        return Err(bad("length mismatch"));
    }
    let mut hasher = head.hasher();
    let mut at = PAGE as u64;
    let mut section = |bytes: usize, sink: &mut dyn FnMut(usize, &[u8])| -> io::Result<()> {
        let mut done = 0;
        while done < bytes {
            let n = (bytes - done).min(BOUNCE);
            let buf = &mut bounce.bytes()[..padded(n) as usize];
            file.read_exact_at(buf, at)?;
            hasher.update(&buf[..n]);
            sink(done, &buf[..n]);
            at += buf.len() as u64;
            done += n;
        }
        Ok(())
    };
    let want = u32_bytes(prefix);
    // Whether other tokens mean another prefix or damage, the checksum tells.
    let mut same = true;
    section(want.len(), &mut |off, b| same &= want[off..off + b.len()] == *b)?;
    let mut logits = Vec::with_capacity(head.logits as usize);
    section(head.logits as usize * 4, &mut |_, b| {
        logits.extend(b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())));
    })?;
    let mut state = Vec::with_capacity(head.state as usize);
    section(head.state as usize, &mut |_, b| state.extend_from_slice(b))?;
    if hasher.finish() != checksum {
        return Err(bad("checksum mismatch"));
    }
    Ok(same.then(|| Checkpoint { len: prefix.len(), logits: (!logits.is_empty()).then_some(logits), state }))
}

/// A restored prefix.
#[derive(Clone, PartialEq, Debug)]
pub struct Checkpoint {
    /// Tokens covered.
    pub len: usize,
    /// Logits of the last covered token, if they were stored.
    pub logits: Option<Vec<f32>>,
    pub state: Vec<u8>,
}

struct Entry {
    bytes: u64,
    has_logits: bool,
    used: SystemTime,
}

/// Directory of checkpoints with least-recently-used eviction. File names are
/// `<hash>-<token count>[l].pfx`, so lookups only probe prefix lengths that exist.
pub struct DiskPrefixCache {
    dir: PathBuf,
    fingerprint: u64,
    cap_bytes: u64,
    index: HashMap<(PrefixHash, usize), Entry>,
}

fn file_name(hash: PrefixHash, len: usize, has_logits: bool) -> String {
    format!("{:016x}{:016x}-{len}{}.pfx", hash.h1, hash.h2, if has_logits { "l" } else { "" })
}

fn parse_name(name: &str) -> Option<(PrefixHash, usize, bool)> {
    let (hash, len) = name.strip_suffix(".pfx")?.split_once('-')?;
    if hash.len() != 32 || !hash.is_ascii() {
        return None;
    }
    let half = |s: &str| u64::from_str_radix(s, 16).ok();
    let hash = PrefixHash { h1: half(&hash[..16])?, h2: half(&hash[16..])? };
    let digits = len.strip_suffix('l').unwrap_or(len);
    Some((hash, digits.parse().ok()?, digits.len() != len.len()))
}

impl DiskPrefixCache {
    /// `$XDG_CACHE_HOME/lnl-engine/prefix`, falling back to `~/.cache`.
    pub fn default_dir() -> PathBuf {
        std::env::var_os("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
            .or_else(|| std::env::var_os("HOME").map(|h| Path::new(&h).join(".cache")))
            .unwrap_or_else(std::env::temp_dir)
            .join("lnl-engine/prefix")
    }

    /// Open or create `dir`. Prompts are private: the directory is created
    /// `0700` and files `0600`.
    pub fn open(dir: impl Into<PathBuf>, fingerprint: u64, cap_bytes: u64) -> io::Result<Self> {
        let dir = dir.into();
        fs::DirBuilder::new().recursive(true).mode(0o700).create(&dir)?;
        let mut index = HashMap::new();
        for entry in fs::read_dir(&dir)?.flatten() {
            let Ok(meta) = entry.metadata() else { continue };
            let name = entry.file_name();
            let Some(name) = name.to_str().filter(|_| meta.is_file()) else { continue };
            if let Some((hash, len, has_logits)) = parse_name(name) {
                let used = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
                index.insert((hash, len), Entry { bytes: meta.len(), has_logits, used });
            } else if name.ends_with(".pfx.tmp") {
                // Left behind by a crash, unless another server is writing it now.
                let age = meta.modified().ok().and_then(|t| t.elapsed().ok());
                if age.is_some_and(|a| a.as_secs() > 600) {
                    let _ = fs::remove_file(entry.path());
                }
            }
        }
        let mut cache = Self { dir, fingerprint, cap_bytes, index };
        cache.evict(None);
        Ok(cache)
    }

    pub fn len(&self) -> usize {
        self.index.len()
    }

    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    pub fn bytes(&self) -> u64 {
        self.index.values().map(|e| e.bytes).sum()
    }

    fn path(&self, (hash, len): (PrefixHash, usize), has_logits: bool) -> PathBuf {
        self.dir.join(file_name(hash, len, has_logits))
    }

    /// Whether `tokens` is already stored (with logits, if asked for).
    pub fn contains(&self, tokens: &[u32], need_logits: bool) -> bool {
        let key = (hash_prefix(self.fingerprint, tokens), tokens.len());
        self.index.get(&key).is_some_and(|e| e.has_logits || !need_logits)
    }

    /// Length of the longest stored prefix of `tokens`, all of it included.
    pub fn longest(&self, tokens: &[u32]) -> usize {
        let lens: BTreeSet<usize> = self.index.keys().map(|k| k.1).filter(|&n| n <= tokens.len()).collect();
        lens.into_iter().rev().find(|&n| self.contains(&tokens[..n], false)).unwrap_or(0)
    }

    /// Store the state after `tokens`. Returns whether the entry was kept: one
    /// larger than the whole cap is not written.
    pub fn save(&mut self, tokens: &[u32], logits: Option<&[f32]>, state: &[u8]) -> io::Result<bool> {
        let logits = logits.unwrap_or(&[]);
        let head = Header {
            fingerprint: self.fingerprint,
            tokens: tokens.len() as u64,
            logits: logits.len() as u64,
            state: state.len() as u64,
        };
        let bytes = head.file_len().unwrap_or(u64::MAX);
        if tokens.is_empty() || bytes > self.cap_bytes {
            return Ok(false);
        }
        let key = (hash_prefix(self.fingerprint, tokens), tokens.len());
        let has_logits = !logits.is_empty();
        let path = self.path(key, has_logits);
        let tmp = self.dir.join(format!("{}-{:?}.pfx.tmp", std::process::id(), std::thread::current().id()));
        let _ = fs::remove_file(&tmp);
        let written = write_file(&tmp, head, [u32_bytes(tokens), f32_bytes(logits), state])
            .and_then(|()| fs::rename(&tmp, &path));
        if let Err(e) = written {
            let _ = fs::remove_file(&tmp);
            return Err(e);
        }
        let old = self.index.insert(key, Entry { bytes, has_logits, used: SystemTime::now() });
        if old.is_some_and(|o| o.has_logits != has_logits) {
            let _ = fs::remove_file(self.path(key, !has_logits));
        }
        self.evict(Some(key));
        Ok(true)
    }

    /// Restore the longest stored prefix of `prompt` with more than `min_len`
    /// tokens. A checkpoint of the whole prompt only counts if it has logits,
    /// because there is no token left to compute them from. Unreadable entries
    /// are dropped, those of other prefixes are left alone, and the next shorter
    /// one is tried.
    pub fn load_longest(&mut self, prompt: &[u32], min_len: usize) -> Option<Checkpoint> {
        let lens: BTreeSet<usize> =
            self.index.keys().map(|k| k.1).filter(|&n| n > min_len && n <= prompt.len()).collect();
        for &len in lens.iter().rev() {
            let key = (hash_prefix(self.fingerprint, &prompt[..len]), len);
            let Some(entry) = self.index.get_mut(&key) else { continue };
            if len == prompt.len() && !entry.has_logits {
                continue;
            }
            let has_logits = entry.has_logits;
            entry.used = SystemTime::now();
            let path = self.path(key, has_logits);
            match read_file(&path, self.fingerprint, &prompt[..len]) {
                Ok(None) => {}
                Ok(Some(ck)) => {
                    if let Ok(f) = File::open(&path) {
                        let _ = f.set_modified(SystemTime::now());
                    }
                    return Some(ck);
                }
                Err(_) => self.remove(key),
            }
        }
        None
    }

    /// Drop the checkpoint of exactly `tokens`, e.g. after its state was refused.
    pub fn discard(&mut self, tokens: &[u32]) {
        self.remove((hash_prefix(self.fingerprint, tokens), tokens.len()));
    }

    fn remove(&mut self, key: (PrefixHash, usize)) {
        if let Some(e) = self.index.remove(&key) {
            let _ = fs::remove_file(self.path(key, e.has_logits));
        }
    }

    fn evict(&mut self, keep: Option<(PrefixHash, usize)>) {
        let mut total = self.bytes();
        while total > self.cap_bytes {
            let oldest = self.index.iter().filter(|(k, _)| Some(**k) != keep).min_by_key(|(_, e)| e.used);
            let Some((&key, entry)) = oldest else { break };
            total -= entry.bytes;
            self.remove(key);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("lnl-pfx-{tag}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            Self(dir)
        }

        fn files(&self) -> Vec<PathBuf> {
            fs::read_dir(&self.0).unwrap().map(|e| e.unwrap().path()).collect()
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn state(n: usize) -> Vec<u8> {
        (0..n).map(|i| (i * 37 % 251) as u8).collect()
    }

    #[test]
    fn prefix_hash_deterministic_and_token_sensitive() {
        let toks: Vec<u32> = (0..10_000).collect();
        let h = hash_prefix(42, &toks);
        assert_eq!(h, hash_prefix(42, &toks));
        for has_logits in [false, true] {
            assert_eq!(parse_name(&file_name(h, 10_000, has_logits)), Some((h, 10_000, has_logits)));
        }
        let mut changed = toks.clone();
        changed[9999] = 12345;
        assert_ne!(h, hash_prefix(42, &changed));
        assert_ne!(h, hash_prefix(43, &toks));
        assert_ne!(h, hash_prefix(42, &toks[..9_999]));
    }

    /// Pairs of prompts that an earlier hash could not tell apart: it folded
    /// neighbouring tokens together before mixing them.
    #[test]
    fn similar_prefixes_do_not_replace_each_other() {
        let dir = TempDir::new("similar");
        let mut c = DiskPrefixCache::open(&dir.0, 9, 1 << 30).unwrap();
        let base: Vec<u32> = (0..1024).map(|i| 100 + i * 37 % 60_000).collect();
        let mut prompts = vec![base.clone()];
        for edits in [[(0, 1), (2, 1 << 15)], [(1, 1), (2, 1 << 13)], [(5, 1), (7, 1 << 15)]] {
            let mut p = base.clone();
            for (at, x) in edits {
                p[at] ^= x;
            }
            prompts.push(p);
        }
        for bit in 0..32 {
            let mut p = base.clone();
            (p[1], p[3]) = (p[1] ^ 1 << bit, p[3] ^ 1u32.rotate_left(bit + 19));
            prompts.push(p);
        }
        for (i, p) in prompts.iter().enumerate() {
            c.save(p, None, &state(i + 1)).unwrap();
        }
        assert_eq!((c.len(), dir.files().len()), (prompts.len(), prompts.len()));
        for (i, p) in prompts.iter().enumerate() {
            let more = [&p[..], &[7]].concat();
            assert_eq!(c.load_longest(&more, 0).map(|ck| ck.state), Some(state(i + 1)), "prompt {i}");
        }
    }

    /// Should two prefixes share a hash after all, a lookup of one must not
    /// delete the other's file.
    #[test]
    fn a_hash_collision_is_a_miss_that_deletes_nothing() {
        let dir = TempDir::new("collide");
        let (a, b): (Vec<u32>, Vec<u32>) = ((0..1024).collect(), (1..1025).collect());
        let mut c = DiskPrefixCache::open(&dir.0, 7, 1 << 30).unwrap();
        c.save(&b[..100], None, &state(5)).unwrap();
        c.save(&a, None, &state(9)).unwrap();
        // The file of `a`, where `b` would be.
        let at = |c: &DiskPrefixCache, t: &[u32]| c.path((hash_prefix(7, t), t.len()), false);
        fs::rename(at(&c, &a), at(&c, &b)).unwrap();
        let mut c = DiskPrefixCache::open(&dir.0, 7, 1 << 30).unwrap();
        let more = [&b[..], &[7]].concat();
        assert_eq!(c.load_longest(&more, 0).unwrap().len, 100);
        assert_eq!((c.len(), at(&c, &b).exists()), (2, true));
        // Storing `b` takes the place over.
        c.save(&b, None, &state(3)).unwrap();
        assert_eq!(c.load_longest(&more, 0).unwrap().state, state(3));
    }

    #[test]
    fn payload_hasher_chunking_is_equivalent() {
        let data = state(1000);
        for size in [1, 13, 32, 33, 999] {
            let mut whole = PayloadHasher::new();
            whole.update(&data);
            let mut split = PayloadHasher::new();
            data.chunks(size).for_each(|c| split.update(c));
            assert_eq!(whole.finish(), split.finish(), "chunk {size}");
        }
    }

    #[test]
    fn roundtrip_and_longest_prefix_lookup() {
        let dir = TempDir::new("roundtrip");
        let mut c = DiskPrefixCache::open(&dir.0, 7, 1 << 30).unwrap();
        let toks: Vec<u32> = (0..5000).map(|i| i * 3).collect();
        // Larger than the bounce buffer, and not page-sized.
        let (short, long) = (state(100), state(BOUNCE * 2 + 777));
        let logits = [1.5f32, -2.0, f32::MIN_POSITIVE];
        assert!(c.save(&toks[..64], None, &short).unwrap());
        assert!(c.save(&toks[..3001], Some(&logits), &long).unwrap());

        let hit = c.load_longest(&toks, 0).unwrap();
        assert_eq!(hit, Checkpoint { len: 3001, logits: Some(logits.to_vec()), state: long });
        assert_eq!(c.load_longest(&toks[..3001], 0).unwrap().len, 3001);
        assert_eq!(c.load_longest(&toks[..3000], 0).unwrap().len, 64);
        // A complete prompt without logits cannot be continued from.
        assert!(c.load_longest(&toks[..64], 0).is_none());
        assert!(c.load_longest(&toks[..3000], 64).is_none());
        assert!(c.contains(&toks[..64], false) && !c.contains(&toks[..64], true));
        assert_eq!([63, 64, 3000, 5000].map(|n| c.longest(&toks[..n])), [0, 64, 64, 3001]);
        // Adding logits replaces the entry.
        assert!(c.save(&toks[..64], Some(&logits), &short).unwrap());
        assert_eq!((c.len(), dir.files().len()), (2, 2));
        assert_eq!(c.load_longest(&toks[..64], 0).unwrap().state, short);

        assert_eq!(fs::metadata(&dir.0).unwrap().permissions().mode() & 0o777, 0o700);
        for f in dir.files() {
            assert_eq!(fs::metadata(f).unwrap().permissions().mode() & 0o777, 0o600);
        }
    }

    #[test]
    fn corruption_is_rejected_and_falls_back() {
        let dir = TempDir::new("corrupt");
        let toks: Vec<u32> = (0..300).collect();
        let damage: [fn(&mut Vec<u8>); 5] = [
            |b| *b.last_mut().unwrap() ^= 0,            // control: intact
            |b| b[2 * PAGE + 50] ^= 1,                  // state
            |b| b[PAGE + 4] ^= 1,                       // tokens
            |b| b.truncate(PAGE + 10),                  // torn file
            |b| b[16..40].fill(0xff),                   // absurd lengths
        ];
        for (i, f) in damage.iter().enumerate() {
            let mut c = DiskPrefixCache::open(&dir.0, 7, 1 << 30).unwrap();
            c.save(&toks[..100], None, &state(10)).unwrap();
            c.save(&toks[..200], None, &state(5000)).unwrap();
            let path = c.path((hash_prefix(7, &toks[..200]), 200), false);
            let mut bytes = fs::read(&path).unwrap();
            f(&mut bytes);
            fs::write(&path, bytes).unwrap();
            assert_eq!(c.load_longest(&toks, 0).unwrap().len, if i == 0 { 200 } else { 100 }, "case {i}");
            assert_eq!(path.exists(), i == 0);
        }
    }

    #[test]
    fn lru_cap_evicts_oldest_entries() {
        let dir = TempDir::new("lru");
        // Each entry takes three pages.
        let mut c = DiskPrefixCache::open(&dir.0, 7, 6 * PAGE as u64).unwrap();
        let prompt = |i: u32| vec![i; 10];
        let more = |i: u32| vec![i; 11];
        assert!(!c.save(&prompt(0), None, &state(9 * PAGE)).unwrap(), "larger than the cap");
        for i in 0..2 {
            assert!(c.save(&prompt(i), None, &state(100)).unwrap());
            std::thread::sleep(std::time::Duration::from_millis(15));
        }
        assert!(c.load_longest(&more(0), 0).is_some());
        std::thread::sleep(std::time::Duration::from_millis(15));
        c.save(&prompt(2), None, &state(100)).unwrap();
        let held = |c: &DiskPrefixCache| [0, 1, 2].map(|i| c.contains(&prompt(i), false));
        assert_eq!(held(&c), [true, false, true]);
        assert_eq!((c.bytes(), dir.files().len()), (6 * PAGE as u64, 2));
        // Recency survives a restart, and a smaller cap applies at once.
        let c = DiskPrefixCache::open(&dir.0, 7, 3 * PAGE as u64).unwrap();
        assert_eq!(held(&c), [false, false, true]);
    }

    #[test]
    fn restart_finds_entries_and_other_models_do_not() {
        let dir = TempDir::new("restart");
        let toks: Vec<u32> = (0..500).collect();
        DiskPrefixCache::open(&dir.0, 7, 1 << 30).unwrap().save(&toks, Some(&[1.0]), &state(9)).unwrap();
        let mut other = DiskPrefixCache::open(&dir.0, 8, 1 << 30).unwrap();
        assert!(other.load_longest(&toks, 0).is_none());
        let mut same = DiskPrefixCache::open(&dir.0, 7, 1 << 30).unwrap();
        assert_eq!(same.load_longest(&toks, 0).unwrap().state, state(9));
        same.discard(&toks);
        assert!(same.is_empty() && dir.files().is_empty());
    }

    #[test]
    fn fingerprint_sees_the_whole_file() {
        let dir = TempDir::new("fingerprint");
        fs::create_dir_all(&dir.0).unwrap();
        let path = dir.0.join("w");
        let mut data = state(64 * PAGE);
        let print = |data: &[u8], salt: &str| {
            fs::write(&path, data).unwrap();
            model_fingerprint(&path, salt).unwrap()
        };
        let base = print(&data, "a");
        assert_eq!(base, print(&data, "a"));
        assert_ne!(base, print(&data, "b"));
        data[40 * PAGE] ^= 1;
        assert_ne!(base, print(&data, "a"));
        print(&[], "a");
    }
}
