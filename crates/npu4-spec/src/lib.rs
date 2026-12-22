//! Speculative decoding, independent of any model or compute backend.
//!
//! | module | role |
//! |---|---|
//! | [`tree`] | draft trees, ancestor masks, short-conv tap tables, greedy acceptance |
//! | [`dflash2`] | DFlash2 pairwise selector, dynamic out-of-head tail, exact `cm` |
//! | [`lookup`] | n-gram suffix matching within and across requests |
//! | [`bandit`] | draft-length policies: tokens/ms bandit and EWMA scheduler |
//! | [`accept`] | lossless acceptance and residual sampling |
//!
//! Tree verification is zero-rollback: a round computes all nodes against
//! read-only committed state and only the accepted path is committed.

pub mod accept;
pub mod bandit;
pub mod dflash2;
pub mod lookup;
pub mod tree;
