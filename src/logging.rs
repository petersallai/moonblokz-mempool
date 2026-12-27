//! This crate's log record (FR64): an eviction. The one place outside the
//! tests that knows the `logging` feature (DEC-634); records go through the
//! `log` crate (DEC-625). The blockchain writes every other change of an entry,
//! because it knows the reason.

#[cfg(feature = "logging")]
use moonblokz_chain_types::TransactionView;

/// The entry with these bytes is about to go to make room (FR33).
#[cfg(feature = "logging")]
#[cold]
#[inline(never)]
pub(crate) fn evicted(entry: &[u8]) {
    struct Hex([u8; 32]);
    impl core::fmt::Display for Hex {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            self.0.iter().try_for_each(|byte| write!(f, "{byte:02x}"))
        }
    }
    if let Some(tx) = TransactionView::from_bytes(entry) {
        log::debug!(
            "tx-state tx={} change=evicted cause=capacity block=none",
            Hex(tx.hash())
        );
    }
}

#[cfg(not(feature = "logging"))]
#[inline(always)]
pub(crate) fn evicted(_entry: &[u8]) {}
