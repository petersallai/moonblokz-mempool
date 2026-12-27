#![no_std]

//! # moonblokz-mempool
//!
//! Bounded `no_std` MoonBlokz mempool: a compacted byte-buffer + fixed-size
//! index that holds pending transactions within a fixed memory budget (FR30).
//!
//! **Leaf-crate discipline.** Depends only on `moonblokz-chain-types`
//! (`TransactionView<'_>`) and `rand_xoshiro` (Story 2.2 eviction PRNG).
//! **No** dependency on `moonblokz-blockchain` — the blockchain hands a
//! caller-derived 32-byte `sub_seed` to [`Mempool::init`] (DEC-377) and the
//! mempool runs standalone.
//!
//! ## Storage contract (FR30)
//!
//! - `compact_buffer: [u8; COMPACT_BYTES]` — contiguous serialized transaction
//!   bytes, gap-free from index 0 to `byte_usage`.
//! - `index: [Option<IndexEntry>; MAX_ENTRIES]` — fixed-capacity index with
//!   `(start, length, hash_crc32, transaction_fee, is_deferred, is_verified,
//!   is_scan_pending, is_own)` per entry. The contiguous-storage invariant is enforced after
//!   every mutation.
//!
//! ## Story scope
//!
//! Story 2.1 implements the storage contract (admission when space is
//! available, lookup, removal-with-compaction, eligibility flag toggling,
//! borrowed iteration). Story 2.2 layers the FR33 ownership-differentiated
//! capacity-pressure eviction on top. Story 7.4 adds the FR32 surfaces the
//! blockchain drives — removal (DEC-362, DEC-363) and Deferred marking
//! (DEC-366) by a caller predicate, `clear` (DEC-315) and the verified bit
//! (DEC-364) — while every key and window rule stays the blockchain's. Story
//! 7.5 adds the FR15 surfaces — a slot cursor over the Deferred entries and
//! their settlement (DEC-371..374), the scan-pending flag (DEC-373) — and
//! FR13's own-first choice (DEC-376); `recheck_eligibility` is retired
//! (DEC-314). Story 7.8 orders FR33's victims by class, non-own Deferred
//! entries first (DEC-383).

mod logging;

use moonblokz_chain_types::{MAX_BLOCK_SIZE, TransactionView};
use rand_xoshiro::Xoshiro256PlusPlus;
use rand_xoshiro::rand_core::{RngCore, SeedableRng};

/// Index entry pointing at a transaction inside `compact_buffer`.
///
/// This is deliberately private storage metadata rather than public API; code
/// in this module uses direct field access to avoid embedded-unfriendly accessor
/// boilerplate. `Copy + Clone` are derived solely so `[None; MAX_ENTRIES]`
/// array initialization works in `const fn`-style construction. The layout
/// stays deliberately straightforward for Story 2.1; Story 2.2 may compact this
/// further if the architecture §6.8 per-entry budget becomes load-bearing.
#[derive(Copy, Clone)]
#[cfg_attr(any(test, feature = "test-oracle"), derive(PartialEq, Eq))]
struct IndexEntry {
    // `u32` offsets (DEC-223): the capacity stays at least one block, and a
    // block-size tier above `u16` needs a compact buffer above 64 KB.
    start: u32,
    length: u32,
    // Hash lookup uses `hash_crc32` as a prefilter. Priority ordering and
    // later block assembly consume `transaction_fee`; it is supplied by the
    // blockchain caller at admission time so UTXO-backed complex fees are not
    // recomputed during iteration.
    hash_crc32: u32,
    transaction_fee: u64,
    is_deferred: bool,
    // DEC-364: the entry's signatures were verified against keys on the
    // active head's own ancestry — set at an Accepted add, cleared by the
    // blockchain at every undo of its head. A block holding these exact
    // bytes then skips their verification.
    is_verified: bool,
    // DEC-373: admitted while the FR14 window duplicate scan could not read
    // (DEC-350), so the entry may already be on the chain; FR15 rescans it.
    is_scan_pending: bool,
    is_own: bool,
}

/// The admission flags [`Mempool::try_add`] carries through FR33's eviction
/// paths into the new entry.
#[derive(Copy, Clone)]
struct Flags {
    is_deferred: bool,
    is_verified: bool,
    is_scan_pending: bool,
}

/// FR33's victim classes in eviction order, as `(is_own, is_deferred)`:
/// non-own Deferred, non-own ordinary, own Deferred, own ordinary (DEC-383).
const STAGES: [(bool, bool); 4] = [(false, true), (false, false), (true, true), (true, false)];

/// Outcome of [`Mempool::try_add`].
pub enum AddResult {
    /// The transaction was accepted into the mempool, after FR33 eviction
    /// when it was full.
    Admitted,
    /// The transaction was not accepted: larger than the buffer, or a
    /// non-own arrival FR33 could not make room for — drawn itself, or a
    /// Deferred arrival with no non-own Deferred entry left (DEC-383).
    Rejected,
}

/// Coarse-grained classification of remaining mempool headroom.
///
/// Consumers (Story 7.x FR32 mempool reconciliation, telemetry, tests) read
/// this to decide whether to preemptively drain deferred entries, throttle
/// admission, or simply proceed. The exact byte/slot thresholds are
/// implementation choice; the ordering (`Empty` < `Under` < `Approaching` <
/// `AtCapacity`) is the load-bearing contract.
#[cfg(feature = "introspection")]
#[derive(Copy, Clone, PartialEq, Eq)]
pub enum CapacityPressure {
    /// Mempool is empty.
    Empty,
    /// Both byte usage and slot usage are below 75%.
    Under,
    /// Byte usage or slot usage is between 75% and 95%.
    Approaching,
    /// Byte usage ≥ 95% or every index slot is occupied.
    AtCapacity,
}

/// Bounded MoonBlokz mempool.
///
/// Const generics:
/// - `COMPACT_BYTES`: byte-buffer capacity (architecture §5 default: 20160).
/// - `MAX_ENTRIES`: maximum number of indexed transactions (default: 128).
#[cfg_attr(any(test, feature = "test-oracle"), derive(PartialEq, Eq))]
pub struct Mempool<const COMPACT_BYTES: usize, const MAX_ENTRIES: usize> {
    compact_buffer: [u8; COMPACT_BYTES],
    index: [Option<IndexEntry>; MAX_ENTRIES],
    prng: Xoshiro256PlusPlus,
    byte_usage: u32,
    // `u16` (review of Story 6.15, decision (a)): a large block-size tier holds
    // more than 255 transactions per block, and the mempool must hold one
    // block's worth by count as well as by bytes (DEC-223).
    entry_count: u16,
    own_node_id: u32,
}

impl<const COMPACT_BYTES: usize, const MAX_ENTRIES: usize> Mempool<COMPACT_BYTES, MAX_ENTRIES> {
    // A node that cannot hold a block's worth of transactions cannot take part
    // in the network properly (FR56, DEC-223). A valid transaction never
    // exceeds a block (the chain's limit is enforced at intake, Story 7.3), so
    // this also keeps FR33's drain-to-admit termination exact.
    const COMPACT_BYTES_FITS_A_BLOCK: () = assert!(COMPACT_BYTES >= MAX_BLOCK_SIZE);
    // The index slots must be countable by `entry_count`.
    const ENTRY_COUNT_FITS: () = assert!(MAX_ENTRIES <= u16::MAX as usize);

    /// Constructs the mempool in place, inside caller-provided storage, and
    /// hands back a `&mut` to the initialized value. This is the type's
    /// **only** constructor: there is no by-value `new()`.
    ///
    /// `compact_buffer` alone is ~20 KB at the architecture §5 default
    /// (`COMPACT_BYTES = 20160`) — large enough that, like
    /// `moonblokz_blockchain::api::Blockchain`, no construction technique
    /// *inside* a function that returns `Self` by value can avoid a
    /// transient `size_of::<Self>()`-sized stack allocation somewhere.
    /// Writing straight into `slot` sidesteps that floor entirely; see
    /// `moonblokz_blockchain::api::Blockchain::init`'s doc comment for the
    /// full mechanism and the required embedded usage pattern: call this
    /// from *inside* a `#[embassy_executor::task]` fn, with the destination
    /// `MaybeUninit` declared as a task-local kept alive across an `.await`
    /// — that is what makes Rust's async state-machine lowering place it in
    /// the task's static `TaskStorage` rather than the shared poll-time call
    /// stack.
    ///
    /// Per FR59, nothing is recovered from durable storage — the mempool is
    /// empty on restart by design.
    ///
    /// This function is **safe**: a `&mut MaybeUninit<Self>` already
    /// guarantees a non-null, aligned, exclusively borrowed destination that
    /// is valid for writes, and the caller only receives the `&mut Self` once
    /// every field has been written. The const-generic precondition asserts
    /// run before the first write, and a panic there simply leaves `slot`
    /// uninitialized — a safe state, nothing is dropped.
    ///
    /// # Panics
    /// If `COMPACT_BYTES` does not fit the `u32` byte offsets. A
    /// `COMPACT_BYTES` below `MAX_BLOCK_SIZE` or a `MAX_ENTRIES` above the
    /// `u16` entry count is a compile-time error, not a panic.
    pub fn init(
        slot: &mut core::mem::MaybeUninit<Self>,
        sub_seed: [u8; 32],
        own_node_id: u32,
    ) -> &mut Self {
        #[allow(clippy::let_unit_value)]
        let _ = Self::COMPACT_BYTES_FITS_A_BLOCK;
        #[allow(clippy::let_unit_value)]
        let _ = Self::ENTRY_COUNT_FITS;
        assert!(
            COMPACT_BYTES <= u32::MAX as usize,
            "COMPACT_BYTES must fit in u32 offsets"
        );

        let p = slot.as_mut_ptr();
        // SAFETY: `p` is derived from a live `&mut MaybeUninit<Self>`, so it
        // is non-null, aligned, valid for writes of `Self` and not aliased.
        // Every field is written below; none is read before its write.
        unsafe {
            // Plain all-zero byte buffer: `write_bytes` (memset) is both
            // correct (no representation ambiguity for `u8`) and never
            // materializes a `COMPACT_BYTES`-sized value anywhere, unlike
            // a bulk `.write([0u8; COMPACT_BYTES])` would.
            let compact_buffer_ptr = (&raw mut (*p).compact_buffer).cast::<u8>();
            compact_buffer_ptr.write_bytes(0u8, COMPACT_BYTES);

            // `Option<IndexEntry>` has no guaranteed niche (`IndexEntry`
            // has no `NonZero`/reference field), so `None`'s bit pattern
            // isn't something safe code may assume is all-zero — write
            // real `None` values one at a time instead of memsetting.
            let index_ptr = (&raw mut (*p).index).cast::<Option<IndexEntry>>();
            for i in 0..MAX_ENTRIES {
                index_ptr.add(i).write(None);
            }

            (&raw mut (*p).prng).write(Xoshiro256PlusPlus::from_seed(sub_seed));
            (&raw mut (*p).byte_usage).write(0);
            (&raw mut (*p).entry_count).write(0);
            (&raw mut (*p).own_node_id).write(own_node_id);
        }
        // SAFETY: every field of `Self` was written above.
        unsafe { slot.assume_init_mut() }
    }

    /// The by-value constructor, kept as the **executable specification** of
    /// [`Self::init`]: a plain struct literal, which the language forces to
    /// name every field, so adding a field to `Mempool` is a compile error
    /// here until the literal — and therefore the specification — is updated.
    /// The equivalence test then holds `init` to it field by field.
    ///
    /// Test-only: returning `Self` by value costs a `size_of::<Self>()`-sized
    /// transient (~20 KB), which is exactly what `init` exists to avoid on
    /// the embedded stack. Never a production code path.
    #[cfg(test)]
    fn new(sub_seed: u64, own_node_id: u32) -> Self {
        Self {
            compact_buffer: [0u8; COMPACT_BYTES],
            index: [None; MAX_ENTRIES],
            prng: Xoshiro256PlusPlus::from_seed(test_seed(sub_seed)),
            byte_usage: 0,
            entry_count: 0,
            own_node_id,
        }
    }

    /// Test-only stand-in that goes through the production path: runs
    /// [`Self::init`] into a local slot and moves the finished value out.
    #[cfg(test)]
    fn new_for_test(sub_seed: u64, own_node_id: u32) -> Self {
        let mut slot = core::mem::MaybeUninit::<Self>::uninit();
        Self::init(&mut slot, test_seed(sub_seed), own_node_id);
        // SAFETY: `init` returned, so every field of `slot` is initialized.
        unsafe { slot.assume_init() }
    }

    /// Returns the current number of indexed transactions.
    pub fn entry_count(&self) -> u16 {
        self.entry_count
    }

    /// Returns the current byte-buffer usage. Useful for the FR30 contiguous-
    /// storage invariant verification.
    pub fn byte_usage(&self) -> u32 {
        self.byte_usage
    }

    /// Returns the current capacity pressure band.
    ///
    /// Combines the byte-usage percentage and the slot-usage percentage —
    /// the tighter of the two picks the band. See [`CapacityPressure`] for
    /// band definitions.
    #[cfg(feature = "introspection")]
    pub fn capacity_pressure(&self) -> CapacityPressure {
        if self.entry_count == 0 {
            return CapacityPressure::Empty;
        }
        if (self.entry_count as usize) >= MAX_ENTRIES {
            return CapacityPressure::AtCapacity;
        }
        // Compare against thresholds in u64 to avoid u32 overflow.
        let bu = self.byte_usage as u64;
        let cap = COMPACT_BYTES as u64;
        let ec = self.entry_count as u64;
        let max_ent = MAX_ENTRIES as u64;
        let byte_over_95 = bu * 100 >= cap * 95;
        let slot_over_95 = ec * 100 >= max_ent * 95;
        if byte_over_95 || slot_over_95 {
            return CapacityPressure::AtCapacity;
        }
        let byte_over_75 = bu * 100 >= cap * 75;
        let slot_over_75 = ec * 100 >= max_ent * 75;
        if byte_over_75 || slot_over_75 {
            return CapacityPressure::Approaching;
        }
        CapacityPressure::Under
    }

    /// Attempts to admit `tx` into the mempool.
    ///
    /// When both buffer bytes and an index slot are available, appends `tx`
    /// and returns `Admitted`. When the mempool is full, FR33 evicts by class
    /// until `tx` fits (`evict_for`): the arrival's ownership and, for a
    /// non-own arrival, `is_deferred` decide which classes it may displace
    /// (DEC-383). A Deferred arrival is own only by a signer relation
    /// (DEC-395, [`is_own_transaction`]).
    ///
    /// The buffer-append + index-write pair remains structurally atomic:
    /// both updates happen after the space check with no intervening panic
    /// point.
    ///
    /// `is_verified` records that every signature of `tx` was verified against
    /// the active chain (DEC-364, DEC-374): the blockchain passes it when its
    /// FR14 dry-run verified every signature, Deferred or not.
    /// `is_scan_pending` marks an admission whose duplicate scan could not
    /// read (DEC-373).
    pub fn try_add(
        &mut self,
        tx: TransactionView<'_>,
        transaction_fee: u64,
        is_deferred: bool,
        is_verified: bool,
        is_scan_pending: bool,
    ) -> AddResult {
        let flags = Flags {
            is_deferred,
            is_verified,
            is_scan_pending,
        };
        let tx_len = tx.as_bytes().len();
        let arriving_is_own = is_own_transaction(&tx, self.own_node_id, !is_deferred);

        if tx_len > COMPACT_BYTES {
            return AddResult::Rejected;
        }

        if self.has_room_for(tx_len) {
            return self.insert_tx(tx, transaction_fee, flags, arriving_is_own);
        }

        if !self.evict_for(tx_len, arriving_is_own, flags.is_deferred) {
            return AddResult::Rejected;
        }
        self.insert_tx(tx, transaction_fee, flags, arriving_is_own)
    }

    /// Returns `true` iff both the byte buffer and the index have room for
    /// a transaction of length `tx_len`.
    fn has_room_for(&self, tx_len: usize) -> bool {
        self.byte_usage as usize + tx_len <= COMPACT_BYTES
            && (self.entry_count as usize) < MAX_ENTRIES
    }

    /// Appends `tx` to the buffer and writes its index entry.
    ///
    /// **Precondition:** `self.has_room_for(tx.as_bytes().len())` is `true`.
    /// The two mutations (buffer copy + index write) are structurally
    /// atomic — no panic point between the space check and the increments.
    fn insert_tx(
        &mut self,
        tx: TransactionView<'_>,
        transaction_fee: u64,
        flags: Flags,
        arriving_is_own: bool,
    ) -> AddResult {
        let bytes = tx.as_bytes();
        let tx_len = bytes.len();

        let slot = match find_free_slot(&self.index) {
            Some(s) => s,
            None => return AddResult::Rejected, // unreachable given has_room_for
        };
        let start = self.byte_usage as usize;
        self.compact_buffer[start..start + tx_len].copy_from_slice(bytes);
        let tx_hash = tx.hash();

        self.index[slot] = Some(IndexEntry {
            start: start as u32,
            length: tx_len as u32,
            hash_crc32: crc32_ieee(&tx_hash),
            transaction_fee,
            is_deferred: flags.is_deferred,
            is_verified: flags.is_verified,
            is_scan_pending: flags.is_scan_pending,
            is_own: arriving_is_own,
        });

        self.byte_usage += tx_len as u32;
        self.entry_count += 1;
        AddResult::Admitted
    }

    /// FR33 (DEC-383, DEC-394): evicts until a transaction of `tx_len`
    /// bytes fits, taking the classes of [`STAGES`] in order — non-own
    /// Deferred, non-own ordinary, own Deferred, own ordinary — each victim a
    /// uniform draw over its class in slot order. A class with no entry is
    /// skipped without a draw, so for an own or an ordinary arrival a pool
    /// without Deferred entries draws exactly as before Story 7.8; a non-own
    /// Deferred arrival is refused there without a draw.
    ///
    /// | Arrival | Classes walked | Joins the draw |
    /// |---|---|---|
    /// | own, Deferred or not | all four | never; always fits at the end (`COMPACT_BYTES ≥ MAX_BLOCK_SIZE`) |
    /// | non-own ordinary | all four | from non-own ordinary on |
    /// | non-own Deferred | non-own Deferred only | yes |
    ///
    /// Returns whether the arrival now fits. When it is drawn, or its classes
    /// run out before it fits, it is refused (`false`); the entries already
    /// evicted stay evicted (DEC-082, DEC-394).
    fn evict_for(&mut self, tx_len: usize, own: bool, deferred: bool) -> bool {
        // The classes walked, and the first whose draw the arrival joins.
        let (walked, joins_from) = match (own, deferred) {
            (true, _) => (STAGES.len(), STAGES.len()),
            (false, false) => (STAGES.len(), 1),
            (false, true) => (1, 0),
        };
        for (stage, &(class_own, class_deferred)) in STAGES[..walked].iter().enumerate() {
            // Each eviction removes exactly one entry of the class.
            let mut count = self.count_in(class_own, class_deferred);
            while count > 0 && !self.has_room_for(tx_len) {
                let draws = count + usize::from(stage >= joins_from);
                // `u64` arithmetic: the same victims on a 32-bit node and a
                // 64-bit host for one seed (FR63).
                let pick = (self.prng.next_u64() % draws as u64) as usize;
                if pick == count {
                    return false; // the arrival itself was drawn
                }
                let Some(slot) = self.nth_in(class_own, class_deferred, pick) else {
                    return false; // unreachable: `pick < count`
                };
                if let Some(entry) = &self.index[slot] {
                    logging::evicted(entry_bytes(self, entry));
                }
                self.evict_slot(slot);
                self.compact_after_removal();
                count -= 1;
            }
        }
        self.has_room_for(tx_len)
    }

    /// Number of entries in the FR33 class (`own`, `deferred`).
    fn count_in(&self, own: bool, deferred: bool) -> usize {
        self.index
            .iter()
            .flatten()
            .filter(|entry| entry.is_own == own && entry.is_deferred == deferred)
            .count()
    }

    /// The slot of the `n`-th entry (0-indexed, slot order) of the FR33 class
    /// (`own`, `deferred`), `None` past its last.
    fn nth_in(&self, own: bool, deferred: bool, n: usize) -> Option<usize> {
        self.index
            .iter()
            .enumerate()
            .filter(|(_, slot)| {
                slot.is_some_and(|entry| entry.is_own == own && entry.is_deferred == deferred)
            })
            .nth(n)
            .map(|(at, _)| at)
    }

    /// Nulls out a slot without compacting. Caller must invoke
    /// [`Mempool::compact_after_removal`] to restore the FR30 contiguous-
    /// storage invariant.
    fn evict_slot(&mut self, slot: usize) {
        if self.index[slot].is_some() {
            self.index[slot] = None;
            self.entry_count -= 1;
        }
    }

    /// Lookup by canonical transaction hash. Returns a borrowed view into
    /// `compact_buffer` without copying.
    pub fn get_by_hash(&self, hash: &[u8; 32]) -> Option<TransactionView<'_>> {
        match self.find_by_hash(hash) {
            Some(tx_bytes) => TransactionView::from_bytes(tx_bytes),
            None => None,
        }
    }

    /// `true` iff a transaction with the given canonical hash is present.
    pub fn contains(&self, hash: &[u8; 32]) -> bool {
        self.find_by_hash(hash).is_some()
    }

    /// `true` iff a transaction with the given canonical hash is present and
    /// its signatures were verified against the active chain (DEC-364). The
    /// blockchain skips their verification when a block carries these exact
    /// bytes; the full hash, never the CRC32 prefilter alone, decides.
    pub fn verified_by_hash(&self, hash: &[u8; 32]) -> bool {
        self.find_entry_by_hash(hash)
            .is_some_and(|entry| entry.is_verified)
    }

    /// Clears every entry's verified bit (DEC-364): the blockchain calls it
    /// when it undoes its active head, after which a key an entry was verified
    /// against may differ.
    pub fn clear_verified(&mut self) {
        for entry in self.index.iter_mut().flatten() {
            entry.is_verified = false;
        }
    }

    /// Returns the serialized bytes for a transaction already stored in the
    /// compact buffer.
    fn find_by_hash(&self, hash: &[u8; 32]) -> Option<&[u8]> {
        self.find_entry_by_hash(hash)
            .map(|entry| entry_bytes(self, entry))
    }

    /// The index entry of the transaction with canonical hash `hash`. The one
    /// scan behind every hash lookup.
    ///
    /// `hash_crc32` is an index prefilter only. CRC32 collisions are possible,
    /// so a matching CRC is always followed by the full canonical hash check.
    fn find_entry_by_hash(&self, hash: &[u8; 32]) -> Option<&IndexEntry> {
        let hash_crc32 = crc32_ieee(hash);
        self.index
            .iter()
            .filter_map(|entry| entry.as_ref())
            .filter(|entry| entry.hash_crc32 == hash_crc32)
            .find(|entry| {
                TransactionView::from_bytes(entry_bytes(self, entry))
                    .is_some_and(|tx| &tx.hash() == hash)
            })
    }

    /// Removes every entry, Deferred ones included, whose transaction `pred`
    /// accepts, then compacts once to restore the FR30 contiguous-storage
    /// invariant. Returns the number removed. The blockchain supplies the
    /// FR32 rule — step (2)'s Already-confirmed relation (DEC-362), step (3)'s
    /// window expiry (DEC-363); this crate knows neither.
    pub fn remove_where<F>(&mut self, mut pred: F) -> u16
    where
        F: FnMut(&TransactionView<'_>) -> bool,
    {
        let mut removed = 0u16;
        for slot in 0..MAX_ENTRIES {
            let Some(entry) = self.index[slot].as_ref() else {
                continue;
            };
            if TransactionView::from_bytes(entry_bytes(self, entry)).is_some_and(|tx| pred(&tx)) {
                self.index[slot] = None;
                removed += 1;
            }
        }
        if removed > 0 {
            self.compact_after_removal();
        }
        removed
    }

    /// Marks Deferred every ordinary entry whose transaction `pred` accepts
    /// (FR32 step (2), DEC-366: a competing variant of a UTXO input the block
    /// spent). Nothing moves, and the verified bit is left as it is. Returns
    /// the number marked.
    pub fn defer_where<F>(&mut self, mut pred: F) -> u16
    where
        F: FnMut(&TransactionView<'_>) -> bool,
    {
        let mut marked = 0u16;
        for slot in 0..MAX_ENTRIES {
            let Some(entry) = self.index[slot].as_ref() else {
                continue;
            };
            if entry.is_deferred {
                continue;
            }
            if TransactionView::from_bytes(entry_bytes(self, entry)).is_some_and(|tx| pred(&tx)) {
                if let Some(entry) = self.index[slot].as_mut() {
                    entry.is_deferred = true;
                }
                marked += 1;
            }
        }
        marked
    }

    /// Sets the verified bit of every entry whose transaction `pred` accepts,
    /// Deferred or not (DEC-374): the blockchain records a dry-run's report
    /// that every signature was verified, here the check of the entry
    /// FR13 or FR43 chose. Nothing moves. Returns the number of bits newly set.
    pub fn mark_verified_where<F>(&mut self, mut pred: F) -> u16
    where
        F: FnMut(&TransactionView<'_>) -> bool,
    {
        let mut marked = 0u16;
        for slot in 0..MAX_ENTRIES {
            let Some(entry) = self.index[slot].as_ref() else {
                continue;
            };
            if entry.is_verified {
                continue;
            }
            if TransactionView::from_bytes(entry_bytes(self, entry)).is_some_and(|tx| pred(&tx)) {
                if let Some(entry) = self.index[slot].as_mut() {
                    entry.is_verified = true;
                }
                marked += 1;
            }
        }
        marked
    }

    /// Empties the mempool (DEC-315: a Ready → Collecting re-entry matches the
    /// FR59 restart, which starts empty). The used buffer prefix is zeroed, so
    /// every byte past `byte_usage` is zero again, as after a compaction. The
    /// eviction stream is not reseeded: it continues from the node's seed, so
    /// a replay of the same calls draws the same victims (FR63).
    pub fn clear(&mut self) {
        self.compact_buffer[..self.byte_usage as usize].fill(0);
        for entry in self.index.iter_mut() {
            *entry = None;
        }
        self.byte_usage = 0;
        self.entry_count = 0;
    }

    /// The first Deferred entry at or after `slot`: its slot, its transaction
    /// and whether its duplicate scan is still pending (DEC-373). The
    /// blockchain's FR15 pass walks the Deferred entries with it (DEC-371).
    /// Slots are stable across the pass: [`Self::settle_deferred`] moves
    /// nothing, and a removal's compaction moves offsets, never an entry's
    /// slot.
    pub fn deferred_from(&self, slot: usize) -> Option<(usize, TransactionView<'_>, bool)> {
        (slot..MAX_ENTRIES).find_map(|at| {
            let entry = self.index[at].as_ref().filter(|entry| entry.is_deferred)?;
            TransactionView::from_bytes(entry_bytes(self, entry))
                .map(|tx| (at, tx, entry.is_scan_pending))
        })
    }

    /// Settles the Deferred entry at `slot` after its FR15 judgment: Promoted
    /// (`promote`) makes it ordinary and gives it the full ownership class a
    /// Deferred arrival did not get (DEC-395), `verified` joins its verified
    /// bit (DEC-374), and its duplicate scan is settled (DEC-373). Nothing
    /// moves; an empty or ordinary slot is left as it is.
    pub fn settle_deferred(&mut self, slot: usize, promote: bool, verified: bool) {
        let Some(&entry) = self.index.get(slot).and_then(Option::as_ref) else {
            return;
        };
        if !entry.is_deferred {
            return;
        }
        let is_own = entry.is_own
            || (promote
                && TransactionView::from_bytes(entry_bytes(self, &entry))
                    .is_some_and(|tx| is_own_transaction(&tx, self.own_node_id, true)));
        if let Some(entry) = self.index[slot].as_mut() {
            entry.is_deferred = !promote;
            entry.is_own = is_own;
            entry.is_verified |= verified;
            entry.is_scan_pending = false;
        }
    }

    /// The random choice of FR13 (DEC-376) and FR43 (DEC-603): among the
    /// ordinary entries `qualifies` accepts — it receives each transaction,
    /// its stored fee and its stored `hash_crc32` — the own ones when
    /// `prefer_own` is set and any qualifies (FR13), else all of them. `draw`
    /// is called only when one qualifies; the pick is `draw() % count`, in slot
    /// order. The qualification rule is the blockchain's; this crate holds only the
    /// ownership it already ranks by (FR33, FR45). `qualifies` must be pure:
    /// it is asked twice per entry (counting, then picking), and an answer
    /// that changed between the two could leave the drawn pick unmatched.
    pub fn choose_eligible<Q, D>(
        &self,
        prefer_own: bool,
        mut qualifies: Q,
        draw: D,
    ) -> Option<TransactionView<'_>>
    where
        Q: FnMut(&TransactionView<'_>, u64, u32) -> bool,
        D: FnOnce() -> u64,
    {
        let candidates = |own_only: bool| {
            self.index
                .iter()
                .flatten()
                .filter(move |entry| !entry.is_deferred && (!own_only || entry.is_own))
                .filter_map(|entry| {
                    TransactionView::from_bytes(entry_bytes(self, entry)).map(|tx| (tx, entry))
                })
        };
        let (mut all, mut own) = (0usize, 0usize);
        for (tx, entry) in candidates(false) {
            if qualifies(&tx, entry.transaction_fee, entry.hash_crc32) {
                all += 1;
                own += usize::from(entry.is_own);
            }
        }
        if all == 0 {
            return None;
        }
        let own_only = prefer_own && own > 0;
        let count = if own_only { own } else { all };
        let pick = (draw() % count as u64) as usize;
        candidates(own_only)
            .filter(|(tx, entry)| qualifies(tx, entry.transaction_fee, entry.hash_crc32))
            .nth(pick)
            .map(|(tx, _)| tx)
    }

    /// The stored fee and the length of the entry with the lowest
    /// fee-per-byte among those whose stored `hash_crc32` `pred` accepts,
    /// Deferred ones included: the floor of FR43's preference, the entries a
    /// requester's snapshot names. `None` when `pred` accepts none.
    pub fn lowest_fee_per_byte_where<F>(&self, mut pred: F) -> Option<(u64, usize)>
    where
        F: FnMut(u32) -> bool,
    {
        let mut lowest: Option<(u64, usize)> = None;
        for entry in self.index.iter().flatten() {
            if !pred(entry.hash_crc32) {
                continue;
            }
            let (fee, len) = (entry.transaction_fee, entry.length as usize);
            if lowest.is_none_or(|(low_fee, low_len)| {
                u128::from(fee) * (low_len as u128) < u128::from(low_fee) * (len as u128)
            }) {
                lowest = Some((fee, len));
            }
        }
        lowest
    }

    /// Yields borrowed `TransactionView<'_>`s for all currently-eligible
    /// (non-deferred) mempool entries. No allocation, no state mutation.
    pub fn eligible_iter(&self) -> EntryIter<'_, COMPACT_BYTES, MAX_ENTRIES> {
        EntryIter {
            mempool: self,
            idx: 0,
            include_deferred: false,
        }
    }

    /// Yields borrowed `TransactionView<'_>`s for every mempool entry, Deferred
    /// entries included: the blockchain's FR14 Duplicate-in-mempool search
    /// compares each against its uniqueness key (Story 7.3, DEC-351). The key
    /// itself is the blockchain's; this crate knows none. No allocation, no state
    /// mutation.
    pub fn entries_iter(&self) -> EntryIter<'_, COMPACT_BYTES, MAX_ENTRIES> {
        EntryIter {
            mempool: self,
            idx: 0,
            include_deferred: true,
        }
    }

    /// The first non-Deferred entry ranked strictly after the entry at
    /// `cursor` in the FR45 priority order — fee-per-byte descending, own
    /// before other among equals, ascending `hash_crc32`, then the transaction
    /// bytes; the fee is the one stored at admission —, the top one when
    /// `cursor` is `None`: its slot and its transaction
    /// (`None` too for a cursor that names no slot). The blockchain's FR45 greedy fill (Story 8.3) walks the
    /// order with it, resuming after a dry-run that took `&mut` access and may
    /// have marked the cursor's entry Deferred — the order reads the entry's
    /// stored fields, which a mark does not change, and slots are stable while
    /// nothing is removed. One O(`MAX_ENTRIES`) scan per call (DEC-368).
    pub fn top_after(&self, cursor: Option<usize>) -> Option<(usize, TransactionView<'_>)> {
        let slot = self.next_ranked_after(cursor)?;
        let entry = self.index[slot].as_ref()?;
        TransactionView::from_bytes(entry_bytes(self, entry)).map(|tx| (slot, tx))
    }

    /// The `hash_crc32` of the entry at `slot` (a slot [`Self::top_after`]
    /// returned): the IEEE CRC32 of its canonical transaction hash, the item
    /// the blockchain's FR46 replenishment snapshot lists (DEC-461). `None`
    /// for an empty slot.
    pub fn hash_crc32_at(&self, slot: usize) -> Option<u32> {
        self.index.get(slot)?.as_ref().map(|entry| entry.hash_crc32)
    }

    /// The slot of the best non-Deferred, parsable entry ranked strictly after
    /// the entry at `last` (the top one for `None`): the scan behind
    /// [`Self::top_after`]. [`priority_precedes`] is a strict total order — its
    /// last key is the slot — so a walk yields every eligible entry once
    /// (DEC-368).
    fn next_ranked_after(&self, last: Option<usize>) -> Option<usize> {
        let mut best_slot: Option<usize> = None;
        for slot in 0..MAX_ENTRIES {
            let Some(entry) = self.index[slot].as_ref() else {
                continue;
            };
            if entry.is_deferred {
                continue;
            }
            if TransactionView::from_bytes(entry_bytes(self, entry)).is_none() {
                continue;
            }
            // Only the entries ranked after `last` remain.
            if let Some(last) = last
                && !ranks_before(self, last, slot)
            {
                continue;
            }
            if best_slot.is_none_or(|best| ranks_before(self, slot, best)) {
                best_slot = Some(slot);
            }
        }
        best_slot
    }

    /// Internal: compacts `compact_buffer` and `index` so occupied entries
    /// form a contiguous prefix from offset 0 to `byte_usage`. Called after
    /// every removal batch (`remove_where`, an FR33 eviction).
    fn compact_after_removal(&mut self) {
        // Compact in place to avoid a second `[u8; COMPACT_BYTES]` stack
        // buffer on embedded targets. Survivors are processed in ascending
        // original `start` order by repeatedly selecting the next unprocessed
        // entry; updated entries get smaller/equal starts and are excluded by
        // `last_original_start`.
        let survivor_total = self.index.iter().filter(|entry| entry.is_some()).count();
        let old_byte_usage = self.byte_usage as usize;
        let mut write_offset = 0u32;
        let mut last_original_start: Option<u32> = None;

        for _ in 0..survivor_total {
            let mut next_slot: Option<usize> = None;
            let mut next_start = u32::MAX;

            for (slot, entry_opt) in self.index.iter().enumerate() {
                let entry = match entry_opt {
                    Some(entry) => entry,
                    None => continue,
                };
                if last_original_start.is_some_and(|last| entry.start <= last) {
                    continue;
                }
                if entry.start < next_start {
                    next_start = entry.start;
                    next_slot = Some(slot);
                }
            }

            let slot = next_slot.expect("survivor count and index entries must agree");
            let mut entry = self.index[slot].expect("selected slot must contain an entry");
            let original_start = entry.start;
            let src_start = original_start as usize;
            let src_len = entry.length as usize;
            let dst_start = write_offset as usize;

            if src_start != dst_start {
                self.compact_buffer
                    .copy_within(src_start..src_start + src_len, dst_start);
            }

            entry.start = write_offset;
            self.index[slot] = Some(entry);
            write_offset += entry.length;
            last_original_start = Some(original_start);
        }

        let new_byte_usage = write_offset as usize;
        if new_byte_usage < old_byte_usage {
            self.compact_buffer[new_byte_usage..old_byte_usage].fill(0);
        }

        self.byte_usage = write_offset;
        self.entry_count = survivor_total as u16;
    }
}

/// Iterator over mempool entries: the eligible (non-deferred) ones
/// ([`Mempool::eligible_iter`]) or every entry, Deferred ones included
/// ([`Mempool::entries_iter`]).
pub struct EntryIter<'a, const COMPACT_BYTES: usize, const MAX_ENTRIES: usize> {
    mempool: &'a Mempool<COMPACT_BYTES, MAX_ENTRIES>,
    idx: usize,
    include_deferred: bool,
}

impl<'a, const COMPACT_BYTES: usize, const MAX_ENTRIES: usize> Iterator
    for EntryIter<'a, COMPACT_BYTES, MAX_ENTRIES>
{
    type Item = TransactionView<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        while self.idx < MAX_ENTRIES {
            let slot = self.idx;
            self.idx += 1;
            if let Some(entry) = &self.mempool.index[slot] {
                if entry.is_deferred && !self.include_deferred {
                    continue;
                }
                let start = entry.start as usize;
                let len = entry.length as usize;
                let tx_bytes = &self.mempool.compact_buffer[start..start + len];
                return TransactionView::from_bytes(tx_bytes);
            }
        }
        None
    }
}

/// Whether the entry at `slot` precedes the one at `other` in the FR45
/// priority order. `false` when either slot is empty or out of range, which a
/// caller's cursor can be.
fn ranks_before<const COMPACT_BYTES: usize, const MAX_ENTRIES: usize>(
    mempool: &Mempool<COMPACT_BYTES, MAX_ENTRIES>,
    slot: usize,
    other: usize,
) -> bool {
    // `get`: `slot` may be a caller's cursor (`top_after`), never a panic.
    let (Some(Some(entry)), Some(Some(other_entry))) =
        (mempool.index.get(slot), mempool.index.get(other))
    else {
        return false;
    };
    priority_precedes(
        entry,
        entry_bytes(mempool, entry),
        slot,
        other_entry,
        entry_bytes(mempool, other_entry),
        other,
    )
}

// =================== internal helpers ===================

/// A test's 32-byte sub-seed from a number (the tests' seeds predate DEC-377).
#[cfg(test)]
fn test_seed(n: u64) -> [u8; 32] {
    let mut seed = [0u8; 32];
    seed[..8].copy_from_slice(&n.to_le_bytes());
    seed
}

fn find_free_slot<const N: usize>(index: &[Option<IndexEntry>; N]) -> Option<usize> {
    for (i, e) in index.iter().enumerate() {
        if e.is_none() {
            return Some(i);
        }
    }
    None
}

fn entry_bytes<'a, const COMPACT_BYTES: usize, const MAX_ENTRIES: usize>(
    mempool: &'a Mempool<COMPACT_BYTES, MAX_ENTRIES>,
    entry: &IndexEntry,
) -> &'a [u8] {
    let start = entry.start as usize;
    let len = entry.length as usize;
    &mempool.compact_buffer[start..start + len]
}

fn priority_precedes(
    candidate_entry: &IndexEntry,
    candidate_bytes: &[u8],
    candidate_slot: usize,
    best_entry: &IndexEntry,
    best_bytes: &[u8],
    best_slot: usize,
) -> bool {
    let candidate_scaled = (candidate_entry.transaction_fee as u128) * (best_entry.length as u128);
    let best_scaled = (best_entry.transaction_fee as u128) * (candidate_entry.length as u128);
    if candidate_scaled != best_scaled {
        return candidate_scaled > best_scaled;
    }

    if candidate_entry.is_own != best_entry.is_own {
        return candidate_entry.is_own;
    }

    if candidate_entry.hash_crc32 != best_entry.hash_crc32 {
        return candidate_entry.hash_crc32 < best_entry.hash_crc32;
    }

    match candidate_bytes.cmp(best_bytes) {
        core::cmp::Ordering::Less => true,
        core::cmp::Ordering::Greater => false,
        core::cmp::Ordering::Equal => candidate_slot < best_slot,
    }
}

/// Classifies whether `tx` is own from the local node's perspective.
///
/// Policy resolved during Story 2.1 code review (DEC-081):
/// - node-transfer / registration: own when `initializer == own_node_id`;
/// - complex: own when it has at least one input and any balance input
///   initializer or, when `by_receiver`, any balance output receiver equals
///   `own_node_id`;
/// - UTXO-only / zero-input complex transactions are non-own.
///
/// A Deferred arrival passes `by_receiver = false` (DEC-395): only a signer
/// relation, which free junk cannot forge while the local key is known
/// (DEC-350), makes it own; a balance output naming the local node does not.
fn is_own_transaction(tx: &TransactionView<'_>, own_node_id: u32, by_receiver: bool) -> bool {
    if let Some(nt) = tx.as_node_transfer() {
        return nt.initializer() == own_node_id;
    }
    if let Some(reg) = tx.as_registration() {
        return reg.initializer() == own_node_id;
    }
    let Some(complex) = tx.as_complex() else {
        return false;
    };

    if complex.input_count() == 0 {
        return false;
    }

    for input in complex.inputs() {
        if input
            .as_balance()
            .is_some_and(|balance| balance.initializer() == own_node_id)
        {
            return true;
        }
    }
    by_receiver
        && complex.outputs().any(|output| {
            output
                .as_balance()
                .is_some_and(|balance| balance.receiver() == own_node_id)
        })
}

/// CRC32 over IEEE 802.3 polynomial (`0xEDB88320`) — same default as
/// `crc32fast`. Mempool index entries store this over the canonical
/// transaction hash, not over the full transaction bytes.
fn crc32_ieee(bytes: &[u8]) -> u32 {
    const POLY: u32 = 0xEDB8_8320;
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if (crc & 1) != 0 {
                (crc >> 1) ^ POLY
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

// =================== tests ===================

#[cfg(test)]
mod tests {
    extern crate std;

    use super::*;
    use moonblokz_chain_types::{
        ComplexTransaction, NODE_TRANSFER_SIZE, NodeTransfer, REGISTRATION_SIZE, Registration,
    };
    use moonblokz_chain_types::{MAX_TRANSACTION_SIZE, PUBLIC_KEY_SIZE, SIGNATURE_SIZE};

    // Test instance parameters: small COMPACT_BYTES and MAX_ENTRIES so we
    // can exercise the buffer-full / index-full rejection paths cheaply.
    // At least one block (the `COMPACT_BYTES_FITS_A_BLOCK` invariant) on every
    // block-size tier; 2048 on the reference tier.
    const TEST_COMPACT_BYTES: usize = if MAX_BLOCK_SIZE > 2048 {
        MAX_BLOCK_SIZE
    } else {
        2048
    };
    const TEST_MAX_ENTRIES: usize = 8;
    type TestMempool = Mempool<TEST_COMPACT_BYTES, TEST_MAX_ENTRIES>;

    fn sample_node_transfer(vote: u32, initializer: u32, amount: u64) -> NodeTransfer {
        sample_node_transfer_with_fee(vote, initializer, amount, 1)
    }

    fn sample_node_transfer_with_fee(
        vote: u32,
        initializer: u32,
        amount: u64,
        fee: u32,
    ) -> NodeTransfer {
        sample_node_transfer_with_anchor_and_fee(vote, 0, initializer, amount, fee)
    }

    fn sample_node_transfer_with_anchor(
        vote: u32,
        anchor_sequence: u32,
        initializer: u32,
        amount: u64,
    ) -> NodeTransfer {
        sample_node_transfer_with_anchor_and_fee(vote, anchor_sequence, initializer, amount, 1)
    }

    fn sample_node_transfer_with_anchor_and_fee(
        vote: u32,
        anchor_sequence: u32,
        initializer: u32,
        amount: u64,
        fee: u32,
    ) -> NodeTransfer {
        let sig = [0xAA; SIGNATURE_SIZE];
        NodeTransfer::new(vote, anchor_sequence, initializer, 0, amount, fee, 0, &sig)
    }

    fn sample_registration(new_node_id: u32) -> Registration {
        sample_registration_with_fee(new_node_id, 1)
    }

    fn sample_registration_with_fee(new_node_id: u32, fee: u64) -> Registration {
        let pub_key = [0xBB; PUBLIC_KEY_SIZE];
        let sig = [0xCC; SIGNATURE_SIZE];
        Registration::new(0, 5, 0, new_node_id, 100, fee, &pub_key, &sig, &sig)
    }

    fn test_fee(tx: &TransactionView<'_>) -> u64 {
        if let Some(nt) = tx.as_node_transfer() {
            nt.fee() as u64
        } else if let Some(reg) = tx.as_registration() {
            reg.fee()
        } else if let Some(complex) = tx.as_complex() {
            let mut inputs = 0u64;
            for input in complex.inputs() {
                if let Some(balance) = input.as_balance() {
                    inputs = inputs.saturating_add(balance.amount());
                }
            }
            let mut outputs = 0u64;
            for output in complex.outputs() {
                if let Some(balance) = output.as_balance() {
                    outputs = outputs.saturating_add(balance.amount());
                } else if let Some(utxo) = output.as_utxo() {
                    outputs = outputs.saturating_add(utxo.amount());
                }
            }
            inputs.saturating_sub(outputs)
        } else {
            0
        }
    }

    fn try_add_test_tx<const C: usize, const E: usize>(
        mp: &mut Mempool<C, E>,
        tx: TransactionView<'_>,
        is_deferred: bool,
    ) -> AddResult {
        let transaction_fee = test_fee(&tx);
        mp.try_add(tx, transaction_fee, is_deferred, false, false)
    }

    /// Own / non-own entry counts, Deferred or not (the pre-7.8 FR33 sets).
    fn own_slots<const C: usize, const E: usize>(mp: &Mempool<C, E>) -> usize {
        mp.count_in(true, false) + mp.count_in(true, true)
    }

    fn non_own_slots<const C: usize, const E: usize>(mp: &Mempool<C, E>) -> usize {
        mp.count_in(false, false) + mp.count_in(false, true)
    }

    fn set_entry_hash_crc32<const C: usize, const E: usize>(
        mp: &mut Mempool<C, E>,
        tx_bytes: &[u8],
        hash_crc32: u32,
    ) {
        for slot in 0..E {
            let matches = match mp.index[slot] {
                Some(entry) => entry_bytes(mp, &entry) == tx_bytes,
                None => false,
            };
            if matches {
                mp.index[slot]
                    .as_mut()
                    .expect("matched slot must remain occupied")
                    .hash_crc32 = hash_crc32;
                return;
            }
        }
        panic!("test transaction must be present in mempool");
    }

    /// `init`'s field writes (`compact_buffer` filled via `write_bytes`,
    /// `index` filled element-by-element, the scalars written one by one)
    /// must land every field in its correct default state — verified
    /// directly rather than trusted by construction.
    ///
    /// The destructuring is deliberately exhaustive (no `..`): adding a field
    /// to `Mempool` makes this test fail to *compile* until the new field is
    /// both initialized and asserted here. Never compare two mempools
    /// byte-for-byte for this purpose: padding bytes are uninitialized, and
    /// Miri rejects reading them.
    #[test]
    fn init_sets_expected_defaults() {
        let mut slot = core::mem::MaybeUninit::<TestMempool>::uninit();
        let mp = TestMempool::init(&mut slot, test_seed(0xDEAD_BEEF), 7);

        let Mempool {
            compact_buffer,
            index,
            prng: _, // seeded from `sub_seed`; its state is opaque by design
            byte_usage,
            entry_count,
            own_node_id,
        } = &*mp;

        assert!(compact_buffer.iter().all(|&b| b == 0));
        assert!(index.iter().all(|e| e.is_none()));
        assert_eq!(*byte_usage, 0);
        assert_eq!(*entry_count, 0);
        assert_eq!(*own_node_id, 7);
    }

    /// `init` must produce exactly what the by-value specification `new()`
    /// produces. Both sides are destructured exhaustively (no `..`), so a new
    /// field cannot slip past either the literal in `new()` or this
    /// comparison. Never compare the two byte-for-byte: padding is
    /// uninitialized, and Miri rejects reading it.
    #[test]
    fn init_is_equivalent_to_new() {
        let mut slot = core::mem::MaybeUninit::<TestMempool>::uninit();
        let built = TestMempool::init(&mut slot, test_seed(0xDEAD_BEEF), 7);
        let spec = TestMempool::new(0xDEAD_BEEF, 7);

        let Mempool {
            compact_buffer,
            index,
            prng,
            byte_usage,
            entry_count,
            own_node_id,
        } = &*built;
        let Mempool {
            compact_buffer: spec_compact_buffer,
            index: spec_index,
            prng: spec_prng,
            byte_usage: spec_byte_usage,
            entry_count: spec_entry_count,
            own_node_id: spec_own_node_id,
        } = &spec;

        assert!(compact_buffer[..] == spec_compact_buffer[..]);
        assert!(index[..] == spec_index[..]);
        assert!(prng == spec_prng);
        assert_eq!(byte_usage, spec_byte_usage);
        assert_eq!(entry_count, spec_entry_count);
        assert_eq!(own_node_id, spec_own_node_id);
    }

    /// DEC-223: the index is `u32`, so a compact buffer above 64 KB (needed to
    /// hold one block of a tier above `u16`) admits a transaction stored past
    /// offset 65 535.
    #[test]
    fn a_transaction_is_stored_past_a_u16_offset() {
        const BYTES: usize = 70_000;
        type WideMempool = Mempool<BYTES, 128>;
        let mut mp = WideMempool::new_for_test(0x1234, 42);
        // One balance input and 138 balance outputs, or as many as the largest
        // transaction admits where that is fewer (138 / 138 / 133 under
        // schnorr / min-sig / min-pk: 1890 / 1874 / 1857 B). The 36th entry
        // starts past 65 535 under schnorr and min-sig, the 37th under min-pk.
        const OUTPUTS: u32 = {
            let fit = (MAX_TRANSACTION_SIZE - 7 - (25 + SIGNATURE_SIZE)) / 13;
            if fit < 138 { fit as u32 } else { 138 }
        };
        const LEN: usize = 7 + 25 + SIGNATURE_SIZE + 13 * OUTPUTS as usize;
        for k in 0..40u64 {
            if mp
                .index
                .iter()
                .flatten()
                .any(|e| e.start > u32::from(u16::MAX))
            {
                break;
            }
            let mut cx = ComplexTransaction::new(0);
            assert!(
                cx.add_balance_input(0, 1, 1_000_000 + k, 0, &[0; SIGNATURE_SIZE])
                    .is_ok()
            );
            for receiver in 0..OUTPUTS {
                assert!(cx.add_balance_output(receiver, 1).is_ok());
            }
            let tx = TransactionView::from_bytes(cx.as_bytes()).unwrap();
            assert!(matches!(
                try_add_test_tx(&mut mp, tx, false),
                AddResult::Admitted
            ));
        }
        let past = mp
            .index
            .iter()
            .flatten()
            .max_by_key(|e| e.start)
            .copied()
            .unwrap();
        assert!(
            past.start > u32::from(u16::MAX),
            "an entry starts past 65 535"
        );
        // And it reads back intact from there.
        let start = past.start as usize;
        let stored = &mp.compact_buffer[start..start + past.length as usize];
        assert_eq!(stored.len(), LEN);
        let hash = TransactionView::from_bytes(stored).unwrap().hash();
        assert!(mp.contains(&hash));
    }

    /// Review of Story 6.15, decision (a): `entry_count` is a `u16`, so a
    /// mempool holds more than 255 transactions (a large-tier block's worth).
    /// The `MAX_ENTRIES <= u16::MAX` bound is a compile-time assertion.
    #[test]
    fn more_than_255_entries_are_held() {
        // 300 node transfers (101 / 85 / 133 B per scheme), and at least a block.
        const MANY_BYTES: usize = if MAX_BLOCK_SIZE > 300 * NODE_TRANSFER_SIZE {
            MAX_BLOCK_SIZE
        } else {
            300 * NODE_TRANSFER_SIZE
        };
        type ManyMempool = Mempool<MANY_BYTES, 300>;
        let mut mp = ManyMempool::new_for_test(0x1234, 42);
        for amount in 0..300u64 {
            let nt = sample_node_transfer(0, 1, 1_000 + amount);
            let tx = TransactionView::from_bytes(nt.as_bytes()).unwrap();
            assert!(matches!(
                try_add_test_tx(&mut mp, tx, false),
                AddResult::Admitted
            ));
        }
        assert_eq!(mp.entry_count(), 300);
    }

    #[test]
    fn try_add_admits_when_space_available() {
        let mut mp = TestMempool::new_for_test(0x1234, 42);
        let nt = sample_node_transfer(0, 1, 100);
        let tx = TransactionView::from_bytes(nt.as_bytes()).unwrap();

        match try_add_test_tx(&mut mp, tx, false) {
            AddResult::Admitted => {}
            AddResult::Rejected => panic!("first add must succeed on empty mempool"),
        }
        assert_eq!(mp.entry_count(), 1);
        assert!(mp.byte_usage() > 0);
    }

    #[test]
    fn try_add_at_index_full_triggers_case_1_eviction() {
        // At capacity a non-own ordinary arrival (FR33 Case 1) draws among
        // the non-own ordinary entries and itself; for this seed it evicts
        // one and is admitted. `entry_count` stays at cap.
        let mut mp = TestMempool::new_for_test(0x1234, 42);
        let mut nt_makers: [NodeTransfer; TEST_MAX_ENTRIES] = core::array::from_fn(|i| {
            sample_node_transfer(0, 1, 100 + i as u64) // initializer=1 ≠ own_node_id=42; distinct amounts
        });
        let _ = &mut nt_makers; // silence unused-mut on newer Rust

        // Fill all MAX_ENTRIES slots with non-own txs.
        for nt in nt_makers.iter() {
            let tx = TransactionView::from_bytes(nt.as_bytes()).unwrap();
            assert!(matches!(
                try_add_test_tx(&mut mp, tx, false),
                AddResult::Admitted
            ));
        }
        assert_eq!(mp.entry_count() as usize, TEST_MAX_ENTRIES);

        // Non-own ordinary arrival: Case 1 → eviction + admission.
        let arriving = sample_node_transfer(0, 1, 999);
        let arriving_view = TransactionView::from_bytes(arriving.as_bytes()).unwrap();
        assert!(matches!(
            try_add_test_tx(&mut mp, arriving_view, false),
            AddResult::Admitted
        ));
        assert_eq!(mp.entry_count() as usize, TEST_MAX_ENTRIES);
        // Arriving is now in the mempool.
        let arriving_hash = TransactionView::from_bytes(arriving.as_bytes())
            .unwrap()
            .hash();
        assert!(mp.contains(&arriving_hash));
    }

    // Sized for the reference block (ten 193 B registrations fill 2015 B under
    // Schnorr; eight 225 B / seven 273 B under BLS); a larger tier's minimum
    // buffer would need a different fill.
    #[cfg(feature = "block-size-2015")]
    #[test]
    fn try_add_at_buffer_full_triggers_case_1_eviction() {
        // Use the minimum compile-time-supported capacity and enough slots so
        // bytes, not the index, are the limiting bound. FIT registrations fit
        // (10 × 193 = 1930 under Schnorr); one more would exceed the buffer.
        const MIN_BYTES: usize = MAX_BLOCK_SIZE;
        const FIT: usize = MIN_BYTES / REGISTRATION_SIZE;
        let mut mp: Mempool<MIN_BYTES, 32> = Mempool::new_for_test(0x1001, 42);
        for i in 0..FIT {
            let reg = sample_registration(100 + i as u32); // non-own
            let tx = TransactionView::from_bytes(reg.as_bytes()).unwrap();
            assert!(matches!(
                try_add_test_tx(&mut mp, tx, false),
                AddResult::Admitted
            ));
        }
        assert_eq!(mp.entry_count() as usize, FIT);
        assert!(mp.byte_usage() as usize + REGISTRATION_SIZE > MIN_BYTES);

        // Find a deterministic seed whose first Case 1 draw evicts an
        // existing non-own entry rather than selecting the arriving tx.
        let mut admitted = false;
        for seed in 0..256u64 {
            let mut candidate: Mempool<MIN_BYTES, 32> = Mempool::new_for_test(seed, 42);
            for i in 0..FIT {
                let reg = sample_registration(100 + i as u32);
                let tx = TransactionView::from_bytes(reg.as_bytes()).unwrap();
                let _ = try_add_test_tx(&mut candidate, tx, false);
            }
            let arriving = sample_registration(999);
            let arriving_view = TransactionView::from_bytes(arriving.as_bytes()).unwrap();
            if matches!(
                try_add_test_tx(&mut candidate, arriving_view, false),
                AddResult::Admitted
            ) {
                admitted = true;
                assert_eq!(candidate.entry_count() as usize, FIT);
                assert!(
                    candidate.contains(
                        &TransactionView::from_bytes(arriving.as_bytes())
                            .unwrap()
                            .hash()
                    )
                );
                break;
            }
        }
        assert!(
            admitted,
            "at least one seed in the search window must admit"
        );
    }

    #[test]
    fn get_by_hash_returns_borrowed_view() {
        let mut mp = TestMempool::new_for_test(0x1234, 42);
        let nt = sample_node_transfer(0, 7, 1234);
        let tx_bytes = nt.as_bytes();
        let tx = TransactionView::from_bytes(tx_bytes).unwrap();
        let hash = nt.hash();

        assert!(matches!(
            try_add_test_tx(&mut mp, tx, false),
            AddResult::Admitted
        ));

        let view = mp
            .get_by_hash(&hash)
            .expect("just-added tx must be findable");
        // The returned view must borrow from `compact_buffer` directly —
        // its bytes pointer must be inside the mempool's buffer range.
        let buffer_start = mp.compact_buffer.as_ptr() as usize;
        let buffer_end = buffer_start + TEST_COMPACT_BYTES;
        let view_ptr = view.as_bytes().as_ptr() as usize;
        assert!(view_ptr >= buffer_start && view_ptr < buffer_end);
    }

    #[test]
    fn contains_returns_false_for_absent() {
        let mp = TestMempool::new_for_test(0x1234, 42);
        let fake_hash = [0u8; 32];
        assert!(!mp.contains(&fake_hash));
    }

    #[test]
    fn remove_where_compacts() {
        let mut mp = TestMempool::new_for_test(0x1234, 42);
        let nts: [NodeTransfer; 3] = [
            sample_node_transfer(1, 1, 100),
            sample_node_transfer(2, 2, 200),
            sample_node_transfer(3, 3, 300),
        ];
        let mut hashes: [[u8; 32]; 3] = [[0u8; 32]; 3];
        for i in 0..3 {
            hashes[i] = nts[i].hash();
            let tx = TransactionView::from_bytes(nts[i].as_bytes()).unwrap();
            assert!(matches!(
                try_add_test_tx(&mut mp, tx, false),
                AddResult::Admitted
            ));
        }
        assert_eq!(mp.entry_count(), 3);

        // Remove the middle one.
        assert_eq!(mp.remove_where(|tx| tx.as_bytes() == nts[1].as_bytes()), 1);

        assert_eq!(mp.entry_count(), 2);
        // Buffer shrank.
        let single_tx_len = nts[0].as_bytes().len() as u32;
        assert_eq!(mp.byte_usage(), single_tx_len * 2);
        // Surviving entries are present and findable.
        assert!(mp.contains(&hashes[0]));
        assert!(!mp.contains(&hashes[1]));
        assert!(mp.contains(&hashes[2]));
    }

    #[test]
    fn remove_where_compacts_multiple_gaps_and_clears_tail() {
        let mut mp = TestMempool::new_for_test(0x1234, 42);
        let nt_a = sample_node_transfer(1, 42, 100);
        let reg_b = sample_registration_with_fee(7, 2);
        let nt_c = sample_node_transfer(3, 3, 300);
        let reg_d = sample_registration_with_fee(8, 4);

        assert!(matches!(
            mp.try_add(
                TransactionView::from_bytes(nt_a.as_bytes()).unwrap(),
                11,
                false,
                false,
                false
            ),
            AddResult::Admitted
        ));
        assert!(matches!(
            mp.try_add(
                TransactionView::from_bytes(reg_b.as_bytes()).unwrap(),
                22,
                true,
                false,
                false
            ),
            AddResult::Admitted
        ));
        assert!(matches!(
            mp.try_add(
                TransactionView::from_bytes(nt_c.as_bytes()).unwrap(),
                33,
                false,
                false,
                false
            ),
            AddResult::Admitted
        ));
        assert!(matches!(
            mp.try_add(
                TransactionView::from_bytes(reg_d.as_bytes()).unwrap(),
                44,
                true,
                false,
                false
            ),
            AddResult::Admitted
        ));
        let old_byte_usage = mp.byte_usage() as usize;

        // Both registrations are Deferred: the predicate sees every entry.
        assert_eq!(mp.remove_where(|tx| tx.as_registration().is_some()), 2);

        check_invariant(&mp);
        assert_eq!(mp.entry_count(), 2);
        assert_eq!(
            mp.byte_usage() as usize,
            nt_a.as_bytes().len() + nt_c.as_bytes().len()
        );

        let a_len = nt_a.as_bytes().len();
        let c_len = nt_c.as_bytes().len();
        assert_eq!(&mp.compact_buffer[..a_len], nt_a.as_bytes());
        assert_eq!(&mp.compact_buffer[a_len..a_len + c_len], nt_c.as_bytes());
        assert!(
            mp.compact_buffer[mp.byte_usage() as usize..old_byte_usage]
                .iter()
                .all(|byte| *byte == 0)
        );

        let entry_a = mp
            .index
            .iter()
            .find_map(|entry| {
                let entry = entry.as_ref()?;
                (entry_bytes(&mp, entry) == nt_a.as_bytes()).then_some(*entry)
            })
            .expect("surviving A entry must remain indexed");
        let entry_c = mp
            .index
            .iter()
            .find_map(|entry| {
                let entry = entry.as_ref()?;
                (entry_bytes(&mp, entry) == nt_c.as_bytes()).then_some(*entry)
            })
            .expect("surviving C entry must remain indexed");
        assert_eq!(entry_a.transaction_fee, 11);
        assert!(entry_a.is_own);
        assert!(!entry_a.is_deferred);
        assert_eq!(entry_c.transaction_fee, 33);
        assert!(!entry_c.is_own);
        assert!(!entry_c.is_deferred);
    }

    #[test]
    fn remove_where_all_removed_clears_index_and_buffer() {
        let mut mp = TestMempool::new_for_test(0x1234, 42);
        let nt_a = sample_node_transfer(1, 1, 100);
        let nt_b = sample_node_transfer(2, 2, 200);

        assert!(matches!(
            try_add_test_tx(
                &mut mp,
                TransactionView::from_bytes(nt_a.as_bytes()).unwrap(),
                false
            ),
            AddResult::Admitted
        ));
        assert!(matches!(
            try_add_test_tx(
                &mut mp,
                TransactionView::from_bytes(nt_b.as_bytes()).unwrap(),
                false
            ),
            AddResult::Admitted
        ));
        let old_byte_usage = mp.byte_usage() as usize;

        assert_eq!(mp.remove_where(|_| true), 2);

        check_invariant(&mp);
        assert_eq!(mp.entry_count(), 0);
        assert_eq!(mp.byte_usage(), 0);
        assert!(mp.index.iter().all(|entry| entry.is_none()));
        assert!(
            mp.compact_buffer[..old_byte_usage]
                .iter()
                .all(|byte| *byte == 0)
        );
    }

    #[test]
    fn contiguous_storage_invariant_after_arbitrary_ops() {
        let mut mp = TestMempool::new_for_test(0x1234, 42);
        let nt_a = sample_node_transfer(1, 1, 100);
        let nt_b = sample_node_transfer(2, 2, 200);
        let nt_c = sample_node_transfer(3, 3, 300);

        // Sequence: add A, add B, remove A, add C
        let tx_a = TransactionView::from_bytes(nt_a.as_bytes()).unwrap();
        assert!(matches!(
            try_add_test_tx(&mut mp, tx_a, false),
            AddResult::Admitted
        ));
        check_invariant(&mp);

        let tx_b = TransactionView::from_bytes(nt_b.as_bytes()).unwrap();
        assert!(matches!(
            try_add_test_tx(&mut mp, tx_b, false),
            AddResult::Admitted
        ));
        check_invariant(&mp);

        assert_eq!(mp.remove_where(|tx| tx.as_bytes() == nt_a.as_bytes()), 1);
        check_invariant(&mp);

        let tx_c = TransactionView::from_bytes(nt_c.as_bytes()).unwrap();
        assert!(matches!(
            try_add_test_tx(&mut mp, tx_c, false),
            AddResult::Admitted
        ));
        check_invariant(&mp);
    }

    /// Invariant check: occupied entries form a gap-free region whose
    /// total length equals `byte_usage`.
    fn check_invariant<const C: usize, const E: usize>(mp: &Mempool<C, E>) {
        // Total bytes from index entries
        let total_bytes: u32 = mp
            .index
            .iter()
            .filter_map(|e| e.as_ref())
            .map(|e| e.length)
            .sum();
        assert_eq!(total_bytes, mp.byte_usage());

        // All occupied entries' start..start+length must be inside
        // [0, byte_usage) and must not overlap.
        let mut intervals: [(u32, u32); 256] = [(0, 0); 256];
        let mut n = 0usize;
        for e in mp.index.iter().filter_map(|e| e.as_ref()) {
            intervals[n] = (e.start, e.length);
            n += 1;
        }
        // Sort by start
        for i in 1..n {
            for j in (1..=i).rev() {
                if intervals[j - 1].0 > intervals[j].0 {
                    intervals.swap(j - 1, j);
                } else {
                    break;
                }
            }
        }
        // First entry must start at 0 (gap-free from offset 0)
        if n > 0 {
            assert_eq!(intervals[0].0, 0, "first entry must start at offset 0");
        }
        // Adjacent entries must touch (no gap, no overlap)
        for i in 1..n {
            assert_eq!(
                intervals[i - 1].0 + intervals[i - 1].1,
                intervals[i].0,
                "gap or overlap between entries {} and {}",
                i - 1,
                i
            );
        }
    }

    #[test]
    fn own_classification_follows_resolved_complex_policy() {
        const OWN_NODE_ID: u32 = 7;
        let sig = [0xDD; SIGNATURE_SIZE];
        let address = [0xEE; PUBLIC_KEY_SIZE];

        let mut own_by_balance_input = ComplexTransaction::new(1);
        assert!(
            own_by_balance_input
                .add_balance_input(0, OWN_NODE_ID, 50, 0, &sig)
                .is_ok()
        );
        let tx = TransactionView::from_bytes(own_by_balance_input.as_bytes()).unwrap();
        assert!(is_own_transaction(&tx, OWN_NODE_ID, true));

        let mut own_by_balance_output = ComplexTransaction::new(1);
        assert!(own_by_balance_output.add_utxo_input(7, 0, 50, &sig).is_ok());
        assert!(
            own_by_balance_output
                .add_balance_output(OWN_NODE_ID, 50)
                .is_ok()
        );
        let tx = TransactionView::from_bytes(own_by_balance_output.as_bytes()).unwrap();
        assert!(is_own_transaction(&tx, OWN_NODE_ID, true));

        let mut zero_input_output_to_own = ComplexTransaction::new(1);
        assert!(
            zero_input_output_to_own
                .add_balance_output(OWN_NODE_ID, 50)
                .is_ok()
        );
        let tx = TransactionView::from_bytes(zero_input_output_to_own.as_bytes()).unwrap();
        assert!(!is_own_transaction(&tx, OWN_NODE_ID, true));

        let mut utxo_only = ComplexTransaction::new(1);
        assert!(utxo_only.add_utxo_input(7, 0, 50, &sig).is_ok());
        assert!(utxo_only.add_utxo_output(&address, 50).is_ok());
        let tx = TransactionView::from_bytes(utxo_only.as_bytes()).unwrap();
        assert!(!is_own_transaction(&tx, OWN_NODE_ID, true));
    }

    /// DEC-461: `hash_crc32_at` reads the slot `top_after` names — the CRC32
    /// of the transaction hash — and nothing for an empty slot.
    #[test]
    fn hash_crc32_at_reads_the_ranked_slot() {
        let mut mempool = TestMempool::new_for_test(0x1234, 42);
        let nt = sample_node_transfer_with_anchor(11, 22, 42, 100);
        assert!(matches!(
            try_add_test_tx(
                &mut mempool,
                TransactionView::from_bytes(nt.as_bytes()).unwrap(),
                false
            ),
            AddResult::Admitted
        ));
        let (slot, tx) = mempool.top_after(None).expect("one entry");
        assert_eq!(mempool.hash_crc32_at(slot), Some(crc32_ieee(&tx.hash())));
        assert_eq!(mempool.hash_crc32_at(slot + 1), None);
        assert_eq!(mempool.hash_crc32_at(usize::MAX), None);
    }

    #[test]
    fn try_add_records_hash_crc32() {
        let mut mp = TestMempool::new_for_test(0x1234, 42);
        let nt = sample_node_transfer_with_anchor(11, 22, 42, 100);
        assert!(matches!(
            try_add_test_tx(
                &mut mp,
                TransactionView::from_bytes(nt.as_bytes()).unwrap(),
                false
            ),
            AddResult::Admitted
        ));
        let entry = mp.index.iter().find_map(|entry| entry.as_ref()).unwrap();
        assert_eq!(entry.hash_crc32, crc32_ieee(&nt.hash()));
        assert_ne!(entry.hash_crc32, crc32_ieee(nt.as_bytes()));
    }

    #[test]
    fn try_add_records_supplied_transaction_fee_and_top_after_ranks_it() {
        let mut mp = TestMempool::new_for_test(0x1234, 42);
        let nt = sample_node_transfer_with_fee(0, 5, 100, 1);
        assert!(matches!(
            mp.try_add(
                TransactionView::from_bytes(nt.as_bytes()).unwrap(),
                77,
                false,
                false,
                false
            ),
            AddResult::Admitted
        ));

        let entry = mp.index.iter().find_map(|entry| entry.as_ref()).unwrap();
        assert_eq!(entry.transaction_fee, 77);

        let (tx, fee) = ranked(&mp).next().unwrap();
        assert_eq!(tx.as_bytes(), nt.as_bytes());
        assert_eq!(fee, 77);
    }

    #[test]
    fn try_add_records_own_classification() {
        let mut mp = TestMempool::new_for_test(0x1234, 42);
        let own = sample_node_transfer(0, 42, 100);
        let non_own = sample_node_transfer(0, 7, 100);

        assert!(matches!(
            try_add_test_tx(
                &mut mp,
                TransactionView::from_bytes(own.as_bytes()).unwrap(),
                false
            ),
            AddResult::Admitted
        ));
        assert!(matches!(
            try_add_test_tx(
                &mut mp,
                TransactionView::from_bytes(non_own.as_bytes()).unwrap(),
                false
            ),
            AddResult::Admitted
        ));

        let own_count = mp
            .index
            .iter()
            .filter_map(|entry| entry.as_ref())
            .filter(|entry| entry.is_own)
            .count();
        assert_eq!(own_count, 1);
    }

    #[test]
    fn eligible_iter_filters_deferred() {
        let mut mp = TestMempool::new_for_test(0x1234, 42);
        let nt_a = sample_node_transfer(1, 1, 100);
        let nt_b = sample_node_transfer(2, 2, 200);
        let tx_a = TransactionView::from_bytes(nt_a.as_bytes()).unwrap();
        let tx_b = TransactionView::from_bytes(nt_b.as_bytes()).unwrap();
        assert!(matches!(
            try_add_test_tx(&mut mp, tx_a, false),
            AddResult::Admitted
        ));
        assert!(matches!(
            try_add_test_tx(&mut mp, tx_b, true),
            AddResult::Admitted
        ));

        let eligible_count = mp.eligible_iter().count();
        assert_eq!(eligible_count, 1);
    }

    #[test]
    fn entries_iter_yields_deferred_entries_too() {
        let mut mp = TestMempool::new_for_test(0x1234, 42);
        let nt_a = sample_node_transfer(1, 1, 100);
        let nt_b = sample_node_transfer(2, 2, 200);
        let tx_a = TransactionView::from_bytes(nt_a.as_bytes()).unwrap();
        let tx_b = TransactionView::from_bytes(nt_b.as_bytes()).unwrap();
        assert!(matches!(
            try_add_test_tx(&mut mp, tx_a, false),
            AddResult::Admitted
        ));
        assert!(matches!(
            try_add_test_tx(&mut mp, tx_b, true),
            AddResult::Admitted
        ));

        let mut amounts: [u64; 2] = [0; 2];
        let mut n = 0;
        for tx in mp.entries_iter() {
            amounts[n] = tx.as_node_transfer().unwrap().amount();
            n += 1;
        }
        assert_eq!(n, 2);
        amounts.sort_unstable();
        assert_eq!(amounts, [100, 200]);
    }

    /// The FR45 priority order as `top_after` walks it, with the stored fees.
    fn ranked<const COMPACT_BYTES: usize, const MAX_ENTRIES: usize>(
        mp: &Mempool<COMPACT_BYTES, MAX_ENTRIES>,
    ) -> impl Iterator<Item = (TransactionView<'_>, u64)> {
        let mut cursor = None;
        core::iter::from_fn(move || {
            let (slot, tx) = mp.top_after(cursor)?;
            cursor = Some(slot);
            Some((tx, mp.index[slot].expect("a ranked slot").transaction_fee))
        })
    }

    #[test]
    fn top_after_no_alloc_no_mutation() {
        let mut mp = TestMempool::new_for_test(0x1234, 42);
        let nt = sample_node_transfer(1, 1, 100);
        for _ in 0..5 {
            let tx = TransactionView::from_bytes(nt.as_bytes()).unwrap();
            try_add_test_tx(&mut mp, tx, false);
        }
        let before = mp.entry_count();
        let yielded: usize = ranked(&mp).count();
        assert_eq!(yielded, 5);
        assert_eq!(mp.entry_count(), before, "a walk must not mutate state");
    }

    #[test]
    fn top_after_orders_by_fee_per_byte() {
        let mut mp = TestMempool::new_for_test(0x1234, 42);
        let higher_rate = sample_node_transfer_with_fee(1, 7, 100, 600); // 600 / 101
        let lower_rate = sample_registration_with_fee(2, 1000); // 1000 / REGISTRATION_SIZE

        // Insert lower-rate first to prove the walk is not index-order.
        assert!(matches!(
            try_add_test_tx(
                &mut mp,
                TransactionView::from_bytes(lower_rate.as_bytes()).unwrap(),
                false
            ),
            AddResult::Admitted
        ));
        assert!(matches!(
            try_add_test_tx(
                &mut mp,
                TransactionView::from_bytes(higher_rate.as_bytes()).unwrap(),
                false
            ),
            AddResult::Admitted
        ));

        let mut top = ranked(&mp);
        let (tx, fee) = top.next().unwrap();
        assert_eq!(tx.as_bytes(), higher_rate.as_bytes());
        assert_eq!(fee, 600);
        let (tx, fee) = top.next().unwrap();
        assert_eq!(tx.as_bytes(), lower_rate.as_bytes());
        assert_eq!(fee, 1000);
        assert!(top.next().is_none());
    }

    #[test]
    fn top_after_prefers_own_on_equal_fee_per_byte() {
        let mut mp = TestMempool::new_for_test(0x1234, 42);
        let other = sample_node_transfer_with_fee(1, 7, 100, 5);
        let own = sample_node_transfer_with_fee(2, 42, 100, 5);

        // Insert other first to prove ownership is a priority tie-break.
        assert!(matches!(
            try_add_test_tx(
                &mut mp,
                TransactionView::from_bytes(other.as_bytes()).unwrap(),
                false
            ),
            AddResult::Admitted
        ));
        assert!(matches!(
            try_add_test_tx(
                &mut mp,
                TransactionView::from_bytes(own.as_bytes()).unwrap(),
                false
            ),
            AddResult::Admitted
        ));

        let mut top = ranked(&mp);
        let (tx, fee) = top.next().unwrap();
        assert_eq!(tx.as_bytes(), own.as_bytes());
        assert_eq!(fee, 5);
        let (tx, fee) = top.next().unwrap();
        assert_eq!(tx.as_bytes(), other.as_bytes());
        assert_eq!(fee, 5);
    }

    #[test]
    fn top_after_uses_hash_crc32_tie_break() {
        let mut mp = TestMempool::new_for_test(0x1234, 42);
        let higher_crc = sample_node_transfer_with_fee(1, 7, 100, 5);
        let lower_crc = sample_node_transfer_with_fee(2, 7, 100, 5);

        // Insert higher-CRC first; force CRC values to make the ordering exact
        // and independent of accidental fixture hashes.
        assert!(matches!(
            try_add_test_tx(
                &mut mp,
                TransactionView::from_bytes(higher_crc.as_bytes()).unwrap(),
                false
            ),
            AddResult::Admitted
        ));
        assert!(matches!(
            try_add_test_tx(
                &mut mp,
                TransactionView::from_bytes(lower_crc.as_bytes()).unwrap(),
                false
            ),
            AddResult::Admitted
        ));
        set_entry_hash_crc32(&mut mp, higher_crc.as_bytes(), 20);
        set_entry_hash_crc32(&mut mp, lower_crc.as_bytes(), 10);

        let mut top = ranked(&mp);
        let (tx, fee) = top.next().unwrap();
        assert_eq!(tx.as_bytes(), lower_crc.as_bytes());
        assert_eq!(fee, 5);
        let (tx, fee) = top.next().unwrap();
        assert_eq!(tx.as_bytes(), higher_crc.as_bytes());
        assert_eq!(fee, 5);
    }

    #[test]
    fn top_after_uses_lexicographic_bytes_on_hash_crc32_tie() {
        let mut mp = TestMempool::new_for_test(0x1234, 42);
        let lex_larger = sample_node_transfer_with_fee(2, 7, 100, 5);
        let lex_smaller = sample_node_transfer_with_fee(1, 7, 100, 5);
        assert!(lex_smaller.as_bytes() < lex_larger.as_bytes());

        // Insert lex-larger first; force a hash-CRC collision to exercise the
        // final deterministic byte tie-break.
        assert!(matches!(
            try_add_test_tx(
                &mut mp,
                TransactionView::from_bytes(lex_larger.as_bytes()).unwrap(),
                false
            ),
            AddResult::Admitted
        ));
        assert!(matches!(
            try_add_test_tx(
                &mut mp,
                TransactionView::from_bytes(lex_smaller.as_bytes()).unwrap(),
                false
            ),
            AddResult::Admitted
        ));
        set_entry_hash_crc32(&mut mp, lex_larger.as_bytes(), 0);
        set_entry_hash_crc32(&mut mp, lex_smaller.as_bytes(), 0);

        let mut top = ranked(&mp);
        let (tx, fee) = top.next().unwrap();
        assert_eq!(tx.as_bytes(), lex_smaller.as_bytes());
        assert_eq!(fee, 5);
        let (tx, fee) = top.next().unwrap();
        assert_eq!(tx.as_bytes(), lex_larger.as_bytes());
        assert_eq!(fee, 5);
    }

    // ============ Story 2.2 tests ============

    #[cfg(feature = "introspection")]
    #[test]
    fn capacity_pressure_reports_empty() {
        let mp = TestMempool::new_for_test(0x1234, 42);
        assert!(mp.capacity_pressure() == CapacityPressure::Empty);
    }

    #[cfg(feature = "introspection")]
    #[test]
    fn capacity_pressure_reports_at_capacity_by_slots() {
        let mut mp = TestMempool::new_for_test(0x1234, 42);
        for i in 0..TEST_MAX_ENTRIES {
            let nt = sample_node_transfer(0, 1, 100 + i as u64);
            let tx = TransactionView::from_bytes(nt.as_bytes()).unwrap();
            assert!(matches!(
                try_add_test_tx(&mut mp, tx, false),
                AddResult::Admitted
            ));
        }
        assert!(mp.capacity_pressure() == CapacityPressure::AtCapacity);
    }

    #[cfg(feature = "introspection")]
    #[test]
    fn capacity_pressure_reports_under_and_approaching_bands() {
        // A single small tx in a 1024-byte / 8-slot test mempool → Under.
        let mut mp = TestMempool::new_for_test(0x1234, 42);
        let nt = sample_node_transfer(0, 1, 100);
        let tx = TransactionView::from_bytes(nt.as_bytes()).unwrap();
        assert!(matches!(
            try_add_test_tx(&mut mp, tx, false),
            AddResult::Admitted
        ));
        assert!(mp.capacity_pressure() == CapacityPressure::Under);

        // Fill to ≥75% slot usage but under 95%. Test slot ratio: 8 slots
        // total, 6 filled → 75%. That is the boundary; add exactly 6 to
        // ensure ≥75% but under 95% (8 = 100%).
        let mut mp = TestMempool::new_for_test(0x1234, 42);
        for i in 0..6 {
            let nt = sample_node_transfer(0, 1, 100 + i as u64);
            let tx = TransactionView::from_bytes(nt.as_bytes()).unwrap();
            let _ = try_add_test_tx(&mut mp, tx, false);
        }
        assert!(mp.capacity_pressure() == CapacityPressure::Approaching);
    }

    #[test]
    fn case_1_evicts_non_own_and_admits_non_own_arriving() {
        // Own_node_id = 42; fill with non-own txs (initializer = 1), then
        // arrive with another non-own ordinary one (Case 1): one non-own evicted.
        let mut mp = TestMempool::new_for_test(0x1234, 42);
        for i in 0..TEST_MAX_ENTRIES {
            let nt = sample_node_transfer(0, 1, 100 + i as u64);
            let tx = TransactionView::from_bytes(nt.as_bytes()).unwrap();
            let _ = try_add_test_tx(&mut mp, tx, false);
        }
        let arriving = sample_node_transfer(0, 1, 9999);
        let arriving_view = TransactionView::from_bytes(arriving.as_bytes()).unwrap();
        assert!(matches!(
            try_add_test_tx(&mut mp, arriving_view, false),
            AddResult::Admitted
        ));
        // Arriving is present; overall entry_count unchanged.
        assert_eq!(mp.entry_count() as usize, TEST_MAX_ENTRIES);
        let arriving_hash = TransactionView::from_bytes(arriving.as_bytes())
            .unwrap()
            .hash();
        assert!(mp.contains(&arriving_hash));
    }

    #[test]
    fn case_1_own_only_mempool_arriving_non_own_seed_hits_own_or_arriving() {
        // Fill mempool with own txs (initializer = own_node_id = 42), then
        // arrive with a non-own tx (initializer = 1). The draw picks from
        // {own_slots ∪ arriving}: total = own_count + 1. Depending on the
        // seed, either an own slot is evicted (Admitted) or the arriving is
        // drawn (Rejected).
        let mut mp = TestMempool::new_for_test(0x1234, 42);
        for i in 0..TEST_MAX_ENTRIES {
            let nt = sample_node_transfer(0, 42, 100 + i as u64); // own
            let tx = TransactionView::from_bytes(nt.as_bytes()).unwrap();
            let _ = try_add_test_tx(&mut mp, tx, false);
        }
        assert_eq!(own_slots(&mp), TEST_MAX_ENTRIES);
        assert_eq!(non_own_slots(&mp), 0);

        let arriving = sample_node_transfer(0, 1, 9999); // non-own
        let arriving_view = TransactionView::from_bytes(arriving.as_bytes()).unwrap();
        let result = try_add_test_tx(&mut mp, arriving_view, false);
        // Result is deterministic under fixed seed — either Admitted (own
        // evicted) or Rejected (arriving drawn). Both are valid Case 1
        // outcomes; the test verifies the class, not the specific outcome.
        match result {
            AddResult::Admitted => {
                // The arriving must have replaced an own slot.
                assert_eq!(mp.entry_count() as usize, TEST_MAX_ENTRIES);
                assert!(non_own_slots(&mp) == 1);
                assert!(own_slots(&mp) == TEST_MAX_ENTRIES - 1);
            }
            AddResult::Rejected => {
                // Mempool unchanged.
                assert_eq!(mp.entry_count() as usize, TEST_MAX_ENTRIES);
                assert_eq!(own_slots(&mp), TEST_MAX_ENTRIES);
                assert_eq!(non_own_slots(&mp), 0);
            }
        }
    }

    #[test]
    fn case_3_own_arriving_drains_non_own_first() {
        // Mix: 4 non-own + 4 own = 8 (TEST_MAX_ENTRIES). Own arriving.
        // FR33 Case 3: a non-own entry goes first; the arriving tx admitted.
        let mut mp = TestMempool::new_for_test(0x1234, 42);
        for i in 0..4 {
            let nt = sample_node_transfer(0, 1, 100 + i as u64); // non-own
            let tx = TransactionView::from_bytes(nt.as_bytes()).unwrap();
            let _ = try_add_test_tx(&mut mp, tx, false);
        }
        for i in 0..4 {
            let nt = sample_node_transfer(0, 42, 500 + i as u64); // own
            let tx = TransactionView::from_bytes(nt.as_bytes()).unwrap();
            let _ = try_add_test_tx(&mut mp, tx, false);
        }
        assert_eq!(own_slots(&mp), 4);
        assert_eq!(non_own_slots(&mp), 4);

        let arriving = sample_node_transfer(0, 42, 9999); // own
        let arriving_view = TransactionView::from_bytes(arriving.as_bytes()).unwrap();
        assert!(matches!(
            try_add_test_tx(&mut mp, arriving_view, false),
            AddResult::Admitted
        ));
        // Non-own count must have decreased (a non-own class drained first).
        assert!(non_own_slots(&mp) < 4);
        // Arriving present.
        let arriving_hash = TransactionView::from_bytes(arriving.as_bytes())
            .unwrap()
            .hash();
        assert!(mp.contains(&arriving_hash));
    }

    #[test]
    fn case_3_own_arriving_drains_own_when_no_non_own() {
        // Fill with own txs only, then own arriving (Case 3): the non-own
        // classes are empty, so one own entry goes.
        let mut mp = TestMempool::new_for_test(0x1234, 42);
        for i in 0..TEST_MAX_ENTRIES {
            let nt = sample_node_transfer(0, 42, 100 + i as u64); // own
            let tx = TransactionView::from_bytes(nt.as_bytes()).unwrap();
            let _ = try_add_test_tx(&mut mp, tx, false);
        }
        assert_eq!(own_slots(&mp), TEST_MAX_ENTRIES);

        let arriving = sample_node_transfer(0, 42, 9999); // own
        let arriving_view = TransactionView::from_bytes(arriving.as_bytes()).unwrap();
        assert!(matches!(
            try_add_test_tx(&mut mp, arriving_view, false),
            AddResult::Admitted
        ));
        // Arriving present.
        let arriving_hash = TransactionView::from_bytes(arriving.as_bytes())
            .unwrap()
            .hash();
        assert!(mp.contains(&arriving_hash));
        // Still MAX_ENTRIES total — exactly one own entry evicted to make
        // room for arriving.
        assert_eq!(mp.entry_count() as usize, TEST_MAX_ENTRIES);
    }

    #[test]
    fn eviction_deterministic_from_seed() {
        // Two mempools with identical seed + identical op sequence must
        // reach identical state.
        type Snapshot = [Option<(u64, u32, u32, u32, u32, u32)>; TEST_MAX_ENTRIES];
        fn run_ops(seed: u64) -> (Snapshot, u32, u16) {
            let mut mp = TestMempool::new_for_test(seed, 42);
            // Fill with a mix of own and non-own
            for i in 0..TEST_MAX_ENTRIES {
                let initializer = if i % 2 == 0 { 1 } else { 42 };
                let nt = sample_node_transfer(0, initializer, 100 + i as u64);
                let tx = TransactionView::from_bytes(nt.as_bytes()).unwrap();
                let _ = try_add_test_tx(&mut mp, tx, false);
            }
            // Add 3 more txs to trigger evictions
            for i in 0..3 {
                let nt = sample_node_transfer(0, 42, 9000 + i as u64);
                let tx = TransactionView::from_bytes(nt.as_bytes()).unwrap();
                let _ = try_add_test_tx(&mut mp, tx, false);
            }
            let mut snapshot: Snapshot = [None; TEST_MAX_ENTRIES];
            for (i, e) in mp.index.iter().enumerate() {
                snapshot[i] = e.as_ref().map(|entry| {
                    (
                        entry.transaction_fee,
                        entry.hash_crc32,
                        u32::from(entry.is_deferred) | u32::from(entry.is_verified) << 1,
                        if entry.is_own { 1 } else { 0 },
                        entry.start,
                        entry.length,
                    )
                });
            }
            (snapshot, mp.byte_usage(), mp.entry_count())
        }

        let a = run_ops(0xDEAD_BEEF);
        let b = run_ops(0xDEAD_BEEF);
        assert_eq!(a.1, b.1, "byte_usage must match under identical seed");
        assert_eq!(a.2, b.2, "entry_count must match under identical seed");
        assert_eq!(a.0, b.0, "index contents must match under identical seed");
    }

    #[test]
    fn eviction_preserves_contiguous_storage_invariant() {
        let mut mp = TestMempool::new_for_test(0xF00D, 42);
        // Fill mixed
        for i in 0..TEST_MAX_ENTRIES {
            let initializer = if i % 3 == 0 { 42 } else { 1 };
            let nt = sample_node_transfer(0, initializer, 100 + i as u64);
            let tx = TransactionView::from_bytes(nt.as_bytes()).unwrap();
            let _ = try_add_test_tx(&mut mp, tx, false);
        }
        check_invariant(&mp);

        // Trigger 5 evictions with own arrivals (Case 3)
        for i in 0..5 {
            let nt = sample_node_transfer(0, 42, 9000 + i as u64);
            let tx = TransactionView::from_bytes(nt.as_bytes()).unwrap();
            let _ = try_add_test_tx(&mut mp, tx, false);
            check_invariant(&mp);
        }
    }

    fn entry_of<'a, const C: usize, const E: usize>(
        mp: &'a Mempool<C, E>,
        tx_bytes: &[u8],
    ) -> &'a IndexEntry {
        mp.index
            .iter()
            .flatten()
            .find(|entry| entry_bytes(mp, entry) == tx_bytes)
            .expect("transaction must be present")
    }

    /// DEC-363 / DEC-364: no stored expiry, a verified bool in the padding —
    /// 23 B of fields in 24 B, the `Option` through the bool niche.
    #[test]
    fn index_entry_is_24_bytes() {
        assert_eq!(core::mem::size_of::<Option<IndexEntry>>(), 24);
    }

    /// `remove_where` with a predicate that matches nothing changes nothing.
    #[test]
    fn remove_where_matching_nothing_is_a_no_op() {
        let mut mp = TestMempool::new_for_test(0x1234, 42);
        for i in 0..3u64 {
            let nt = sample_node_transfer(0, 1, 100 + i);
            let tx = TransactionView::from_bytes(nt.as_bytes()).unwrap();
            assert!(matches!(
                try_add_test_tx(&mut mp, tx, i == 1),
                AddResult::Admitted
            ));
        }
        let before = (mp.entry_count(), mp.byte_usage());
        let index_before = mp.index;
        assert_eq!(mp.remove_where(|_| false), 0);
        assert_eq!((mp.entry_count(), mp.byte_usage()), before);
        assert!(mp.index == index_before);
    }

    /// Every other entry, Deferred ones among them, goes in one batch; the
    /// survivors keep their flags and the storage stays contiguous.
    #[test]
    fn remove_where_takes_every_other_entry_in_one_batch() {
        let mut mp = TestMempool::new_for_test(0x1234, 42);
        let nts: [NodeTransfer; 6] =
            core::array::from_fn(|i| sample_node_transfer(0, 1, 100 + i as u64));
        for (i, nt) in nts.iter().enumerate() {
            let tx = TransactionView::from_bytes(nt.as_bytes()).unwrap();
            assert!(matches!(
                mp.try_add(tx, 1, i % 3 == 0, i % 2 == 1, false),
                AddResult::Admitted
            ));
        }
        let removed = mp.remove_where(|tx| {
            nts.iter()
                .step_by(2)
                .any(|nt| nt.as_bytes() == tx.as_bytes())
        });
        assert_eq!(removed, 3);
        check_invariant(&mp);
        assert_eq!(mp.entry_count(), 3);
        for (i, nt) in nts.iter().enumerate() {
            assert_eq!(mp.contains(&nt.hash()), i % 2 == 1);
            if i % 2 == 1 {
                let entry = entry_of(&mp, nt.as_bytes());
                assert_eq!(entry.is_deferred, i % 3 == 0);
                assert!(entry.is_verified);
            }
        }
    }

    /// DEC-366: `defer_where` marks only the ordinary entries it matches,
    /// moves nothing and keeps the verified bit; an already Deferred match is
    /// not counted again.
    #[test]
    fn defer_where_marks_matching_ordinary_entries_in_place() {
        let mut mp = TestMempool::new_for_test(0x1234, 42);
        let a = sample_node_transfer(0, 1, 100);
        let b = sample_node_transfer(0, 2, 200);
        let c = sample_node_transfer(0, 3, 300);
        for (nt, deferred) in [(&a, false), (&b, true), (&c, false)] {
            let tx = TransactionView::from_bytes(nt.as_bytes()).unwrap();
            assert!(matches!(
                mp.try_add(tx, 1, deferred, !deferred, false),
                AddResult::Admitted
            ));
        }
        let usage = mp.byte_usage();
        let starts: [u32; 3] = [&a, &b, &c].map(|nt| entry_of(&mp, nt.as_bytes()).start);
        let marked =
            mp.defer_where(|tx| tx.as_bytes() == a.as_bytes() || tx.as_bytes() == b.as_bytes());
        assert_eq!(marked, 1, "b was Deferred already");
        let ea = entry_of(&mp, a.as_bytes());
        assert!(ea.is_deferred);
        assert!(ea.is_verified, "the signature is still valid on this chain");
        assert!(!entry_of(&mp, c.as_bytes()).is_deferred);
        assert_eq!(mp.byte_usage(), usage);
        assert_eq!(
            [&a, &b, &c].map(|nt| entry_of(&mp, nt.as_bytes()).start),
            starts
        );
        assert_eq!(mp.eligible_iter().count(), 1);
    }

    /// DEC-315: `clear` empties the index, zeroes the used prefix and resets
    /// the counters; the next add starts at offset 0; the eviction stream is
    /// not reseeded.
    #[test]
    fn clear_empties_and_keeps_the_eviction_stream() {
        let mut mp = TestMempool::new_for_test(0x1234, 42);
        for i in 0..3u64 {
            let nt = sample_node_transfer(0, 1, 100 + i);
            let tx = TransactionView::from_bytes(nt.as_bytes()).unwrap();
            assert!(matches!(
                try_add_test_tx(&mut mp, tx, false),
                AddResult::Admitted
            ));
        }
        let used = mp.byte_usage() as usize;
        let prng_before = mp.prng.clone();
        mp.clear();
        assert_eq!(mp.entry_count(), 0);
        assert_eq!(mp.byte_usage(), 0);
        assert!(mp.index.iter().all(|entry| entry.is_none()));
        assert!(mp.compact_buffer[..used].iter().all(|byte| *byte == 0));
        assert!(mp.prng == prng_before);
        let nt = sample_node_transfer(0, 1, 999);
        let tx = TransactionView::from_bytes(nt.as_bytes()).unwrap();
        assert!(matches!(
            try_add_test_tx(&mut mp, tx, false),
            AddResult::Admitted
        ));
        assert_eq!(entry_of(&mp, nt.as_bytes()).start, 0);
        check_invariant(&mp);
    }

    /// DEC-364: the verified bit as admitted, an absent hash, and
    /// `clear_verified`.
    #[test]
    fn verified_by_hash_follows_the_admitted_bit() {
        let mut mp = TestMempool::new_for_test(0x1234, 42);
        let verified = sample_node_transfer(0, 1, 100);
        let unverified = sample_node_transfer(0, 2, 200);
        for (nt, bit) in [(&verified, true), (&unverified, false)] {
            let tx = TransactionView::from_bytes(nt.as_bytes()).unwrap();
            assert!(matches!(
                mp.try_add(tx, 1, false, bit, false),
                AddResult::Admitted
            ));
        }
        assert!(mp.verified_by_hash(&verified.hash()));
        assert!(!mp.verified_by_hash(&unverified.hash()));
        assert!(!mp.verified_by_hash(&[0u8; 32]));
        mp.clear_verified();
        assert!(!mp.verified_by_hash(&verified.hash()));
        assert!(mp.contains(&verified.hash()), "only the bit cleared");
    }

    /// DEC-364: a CRC32 prefilter hit on a verified entry never answers for an
    /// unverified one — the full hash decides.
    #[test]
    fn verified_by_hash_confirms_a_crc_hit_with_the_full_hash() {
        let mut mp = TestMempool::new_for_test(0x1234, 42);
        let first = sample_node_transfer(0, 1, 100); // verified, scanned first
        let second = sample_node_transfer(0, 2, 200); // unverified
        for (nt, bit) in [(&first, true), (&second, false)] {
            let tx = TransactionView::from_bytes(nt.as_bytes()).unwrap();
            assert!(matches!(
                mp.try_add(tx, 1, false, bit, false),
                AddResult::Admitted
            ));
        }
        set_entry_hash_crc32(&mut mp, first.as_bytes(), crc32_ieee(&second.hash()));
        assert!(!mp.verified_by_hash(&second.hash()));
    }

    /// DEC-368: a walk over more than 256 entries yields every eligible entry
    /// exactly once, each one ranked before the next by the full FR45 order
    /// (the old 256-bit bitmap indexed out of bounds at slot 256); Deferred
    /// entries are skipped.
    #[test]
    fn top_after_covers_more_than_256_entries_in_priority_order() {
        const MANY_BYTES: usize = if MAX_BLOCK_SIZE > 300 * NODE_TRANSFER_SIZE {
            MAX_BLOCK_SIZE
        } else {
            300 * NODE_TRANSFER_SIZE
        };
        type ManyMempool = Mempool<MANY_BYTES, 300>;
        let mut mp = ManyMempool::new_for_test(0x1234, 42);
        for i in 0..300u32 {
            // Scrambled fees with ties, own and not own: every tie-break key
            // is exercised; every seventh entry is Deferred.
            let fee = (i * 7919) % 97 + 1;
            let initializer = if i % 3 == 0 { 42 } else { 1 + i % 50 };
            let nt = sample_node_transfer_with_fee(0, initializer, 1_000 + u64::from(i), fee);
            let tx = TransactionView::from_bytes(nt.as_bytes()).unwrap();
            assert!(matches!(
                mp.try_add(tx, u64::from(fee), i % 7 == 0, false, false),
                AddResult::Admitted
            ));
        }
        let slot_of = |bytes: &[u8]| {
            (0..300)
                .find(|&slot| {
                    mp.index[slot]
                        .as_ref()
                        .is_some_and(|entry| entry_bytes(&mp, entry) == bytes)
                })
                .expect("a yielded entry is held")
        };
        let full: [usize; 300] = {
            let mut slots = [usize::MAX; 300];
            for (k, (tx, _)) in ranked(&mp).enumerate() {
                slots[k] = slot_of(tx.as_bytes());
            }
            slots
        };
        let eligible = 300 - (0..300).filter(|i| i % 7 == 0).count();
        assert!(full[..eligible].iter().all(|&slot| slot != usize::MAX));
        assert!(full[eligible..].iter().all(|&slot| slot == usize::MAX));
        for pair in full[..eligible].windows(2) {
            assert!(ranks_before(&mp, pair[0], pair[1]), "in priority order");
        }
        for k in 0..eligible {
            assert!(!full[..k].contains(&full[k]), "no entry twice");
            assert!(!mp.index[full[k]].unwrap().is_deferred, "no Deferred entry");
        }
    }

    /// Story 8.3: `top_after` walks the FR45 priority order, and
    /// resumes after a cursor whose entry was marked Deferred meanwhile (the
    /// FR45 fill defers a candidate its dry-run refuses, DEC-382).
    #[test]
    fn top_after_walks_the_priority_order_and_resumes_past_a_deferred_cursor() {
        let mut mp = TestMempool::new_for_test(0x1234, 42);
        for (i, fee) in [5u32, 9, 9, 2, 7].into_iter().enumerate() {
            let nt = sample_node_transfer_with_fee(0, 1 + i as u32, 1_000 + i as u64, fee);
            let tx = TransactionView::from_bytes(nt.as_bytes()).unwrap();
            assert!(matches!(
                mp.try_add(tx, u64::from(fee), false, false, false),
                AddResult::Admitted
            ));
        }
        let mut expected = [[0u8; NODE_TRANSFER_SIZE]; 5];
        for (k, (tx, _)) in ranked(&mp).enumerate() {
            expected[k].copy_from_slice(tx.as_bytes());
        }
        assert!(
            ranked(&mp).map(|(_, fee)| fee).eq([9, 9, 7, 5, 2]),
            "by fee-per-byte"
        );
        let mut cursor = None;
        for (k, bytes) in expected.iter().enumerate() {
            let (slot, tx) = mp.top_after(cursor).expect("an entry ranks next");
            assert_eq!(tx.as_bytes(), &bytes[..], "step {k}");
            cursor = Some(slot);
            // Deferring the cursor's entry moves nothing in the order.
            if k == 1 {
                assert_eq!(mp.defer_where(|entry| entry.as_bytes() == &bytes[..]), 1);
            }
        }
        assert!(mp.top_after(cursor).is_none(), "the walk ends");
        // A new walk skips the Deferred entry.
        let (_, first) = mp.top_after(None).expect("top");
        assert_eq!(first.as_bytes(), &expected[0][..]);
        let (slot, _) = mp.top_after(None).unwrap();
        let (_, second) = mp.top_after(Some(slot)).expect("next");
        assert_eq!(
            second.as_bytes(),
            &expected[2][..],
            "the Deferred entry is skipped"
        );
        // A cursor naming no slot ends the walk; it does not panic.
        assert!(mp.top_after(Some(usize::MAX)).is_none());
    }

    // ============ Story 7.5 tests ============

    fn add_flagged(
        mp: &mut TestMempool,
        nt: &NodeTransfer,
        fee: u64,
        deferred: bool,
        verified: bool,
        scan_pending: bool,
    ) {
        let tx = TransactionView::from_bytes(nt.as_bytes()).unwrap();
        assert!(matches!(
            mp.try_add(tx, fee, deferred, verified, scan_pending),
            AddResult::Admitted
        ));
    }

    fn entry_crc(mp: &TestMempool, bytes: &[u8]) -> u32 {
        mp.hash_crc32_at(slot_of(mp, bytes)).expect("present")
    }

    fn flags_of(mp: &TestMempool, bytes: &[u8]) -> (bool, bool, bool) {
        let entry = mp
            .index
            .iter()
            .flatten()
            .find(|entry| entry_bytes(mp, entry) == bytes)
            .expect("present");
        (entry.is_deferred, entry.is_verified, entry.is_scan_pending)
    }

    fn slot_of(mp: &TestMempool, bytes: &[u8]) -> usize {
        (0..TEST_MAX_ENTRIES)
            .find(|&i| mp.index[i].is_some_and(|e| entry_bytes(mp, &e) == bytes))
            .expect("present")
    }

    fn starts(mp: &TestMempool) -> [Option<u32>; TEST_MAX_ENTRIES] {
        core::array::from_fn(|i| mp.index[i].map(|e| e.start))
    }

    /// DEC-371..374: the FR15 cursor yields the Deferred entries in slot order
    /// with their scan flag, and settling one moves nothing.
    #[test]
    fn deferred_cursor_and_settlement() {
        let mut mp = TestMempool::new_for_test(0x1234, 42);
        let ordinary = sample_node_transfer(0, 1, 100);
        let deferred = sample_node_transfer(0, 1, 200);
        let pending = sample_node_transfer(0, 1, 300);
        add_flagged(&mut mp, &ordinary, 5, false, true, false);
        add_flagged(&mut mp, &deferred, 5, true, false, false);
        add_flagged(&mut mp, &pending, 5, true, true, true);
        let before = starts(&mp);

        let (a, tx, scan) = mp.deferred_from(0).expect("the first Deferred entry");
        assert_eq!((tx.as_bytes(), scan), (deferred.as_bytes(), false));
        let (b, tx, scan) = mp.deferred_from(a + 1).expect("the second");
        assert_eq!((tx.as_bytes(), scan), (pending.as_bytes(), true));
        assert!(mp.deferred_from(b + 1).is_none());

        mp.settle_deferred(a, false, true);
        assert_eq!(flags_of(&mp, deferred.as_bytes()), (true, true, false));
        mp.settle_deferred(b, true, false);
        assert_eq!(
            flags_of(&mp, pending.as_bytes()),
            (false, true, false),
            "promoted; the verified bit is only ever joined, never cleared"
        );
        // An ordinary slot and an empty or out-of-range one are left alone.
        let ordinary_slot = slot_of(&mp, ordinary.as_bytes());
        mp.settle_deferred(ordinary_slot, false, false);
        assert_eq!(flags_of(&mp, ordinary.as_bytes()), (false, true, false));
        mp.settle_deferred(TEST_MAX_ENTRIES - 1, true, true);
        mp.settle_deferred(TEST_MAX_ENTRIES + 3, true, true);
        assert_eq!(starts(&mp), before, "nothing moved");
        assert_eq!(mp.entry_count(), 3);
        check_invariant(&mp);
    }

    /// DEC-373: a removal compacts the buffer but keeps every entry's slot, so
    /// the FR15 cursor can continue after it.
    #[test]
    fn a_removal_keeps_the_slots() {
        let mut mp = TestMempool::new_for_test(0x1234, 42);
        let txs: [NodeTransfer; 4] =
            core::array::from_fn(|i| sample_node_transfer(0, 1, 100 + i as u64));
        for nt in &txs {
            add_flagged(&mut mp, nt, 5, true, false, false);
        }
        let before: [usize; 4] = core::array::from_fn(|k| slot_of(&mp, txs[k].as_bytes()));
        let second = txs[1].as_bytes();
        assert_eq!(mp.remove_where(|tx| tx.as_bytes() == second), 1);
        for k in [0, 2, 3] {
            assert_eq!(slot_of(&mp, txs[k].as_bytes()), before[k]);
        }
        let (next, tx, _) = mp
            .deferred_from(before[1])
            .expect("the next Deferred entry");
        assert_eq!((next, tx.as_bytes()), (before[2], txs[2].as_bytes()));
        check_invariant(&mp);
    }

    /// DEC-376: `choose_eligible` draws only when something qualifies, prefers
    /// the own entries, skips Deferred ones and picks `draw % count` in slot
    /// order.
    #[test]
    fn choose_eligible_is_own_first_and_draws_only_with_a_candidate() {
        let mut mp = TestMempool::new_for_test(0x1234, 42);
        let other_a = sample_node_transfer(0, 1, 100);
        let other_b = sample_node_transfer(0, 2, 100);
        let own = sample_node_transfer(0, 42, 100);
        let own_deferred = sample_node_transfer(0, 42, 200);
        add_flagged(&mut mp, &other_a, 9, false, false, false);
        add_flagged(&mut mp, &other_b, 9, false, false, false);
        add_flagged(&mut mp, &own_deferred, 9, true, false, false);

        let mut draws = 0;
        assert!(
            mp.choose_eligible(
                true,
                |_, _, _| false,
                || {
                    draws += 1;
                    0
                }
            )
            .is_none()
        );
        assert_eq!(draws, 0, "no candidate, no draw");

        // Only others qualify (the own entry is Deferred): `draw % 2`, in
        // slot order.
        let (slot_a, slot_b) = (
            slot_of(&mp, other_a.as_bytes()),
            slot_of(&mp, other_b.as_bytes()),
        );
        let (low, high) = if slot_a < slot_b {
            (other_a.as_bytes(), other_b.as_bytes())
        } else {
            (other_b.as_bytes(), other_a.as_bytes())
        };
        for (r, expected) in [(0, low), (1, high), (2, low), (5, high)] {
            let chosen = mp
                .choose_eligible(true, |_, fee, _| fee == 9, || r)
                .expect("a candidate");
            assert_eq!(chosen.as_bytes(), expected);
        }

        // An ordinary own entry qualifies: it is the only choice.
        add_flagged(&mut mp, &own, 9, false, false, false);
        for r in 0..4 {
            let chosen = mp
                .choose_eligible(true, |_, fee, _| fee == 9, || r)
                .expect("own");
            assert_eq!(chosen.as_bytes(), own.as_bytes());
        }
        // Without the preference (FR43, DEC-603) every one is a choice.
        let mut seen = [false; 3];
        for r in 0..3 {
            let chosen = mp
                .choose_eligible(false, |_, _, _| true, || r)
                .expect("any");
            for (k, tx) in [&other_a, &other_b, &own].into_iter().enumerate() {
                seen[k] |= chosen.as_bytes() == tx.as_bytes();
            }
        }
        assert_eq!(seen, [true; 3], "own and other alike");
        // The entry's own stored CRC32 reaches the predicate, on both asks.
        let crc = entry_crc(&mp, other_b.as_bytes());
        for r in 0..3 {
            let chosen = mp
                .choose_eligible(false, |_, _, value| value == crc, || r)
                .expect("the entry with this CRC32");
            assert_eq!(chosen.as_bytes(), other_b.as_bytes());
        }
        // The stored fee reaches the predicate.
        assert!(
            mp.choose_eligible(true, |_, fee, _| fee == 10, || 0)
                .is_none()
        );
    }

    /// FR43's floor: the lowest fee-per-byte (not the lowest fee) among the
    /// entries the predicate accepts, a Deferred one included.
    #[test]
    fn the_floor_is_the_lowest_ratio_among_the_accepted_entries() {
        let mut mp = TestMempool::new_for_test(0x1234, 42);
        assert!(mp.lowest_fee_per_byte_where(|_| true).is_none(), "empty");
        let transfer = sample_node_transfer_with_fee(1, 7, 100, 600);
        let registration = sample_registration_with_fee(2, 1000);
        const { assert!(600 * REGISTRATION_SIZE > 1000 * NODE_TRANSFER_SIZE) };
        add_flagged(&mut mp, &transfer, 600, false, false, false);
        let tx = TransactionView::from_bytes(registration.as_bytes()).unwrap();
        assert!(matches!(
            mp.try_add(tx, 1000, false, false, false),
            AddResult::Admitted
        ));
        assert_eq!(
            mp.lowest_fee_per_byte_where(|_| true),
            Some((1000, REGISTRATION_SIZE)),
            "the higher fee, the lower ratio"
        );
        let crc = entry_crc(&mp, transfer.as_bytes());
        assert_eq!(
            mp.lowest_fee_per_byte_where(|value| value == crc),
            Some((600, NODE_TRANSFER_SIZE)),
            "only the accepted ones"
        );
        let deferred = sample_node_transfer(0, 1, 200);
        add_flagged(&mut mp, &deferred, 1, true, false, false);
        assert_eq!(
            mp.lowest_fee_per_byte_where(|_| true),
            Some((1, NODE_TRANSFER_SIZE)),
            "a Deferred entry counts"
        );
        assert!(mp.lowest_fee_per_byte_where(|_| false).is_none());
    }

    /// DEC-373: the scan-pending flag survives every FR33 admission path.
    #[test]
    fn the_scan_flag_survives_eviction() {
        // Non-own entries, the first two Deferred (something a non-own
        // Deferred arrival may displace, DEC-383).
        let fill = |mp: &mut TestMempool| {
            for i in 0..TEST_MAX_ENTRIES as u64 {
                add_flagged(
                    mp,
                    &sample_node_transfer(0, 1, 100 + i),
                    5,
                    i < 2,
                    false,
                    false,
                );
            }
        };
        let mut mp = TestMempool::new_for_test(0x1234, 42);
        fill(&mut mp);
        // FR33 Case 3: an own arrival always admits.
        let own = sample_node_transfer(0, 42, 999);
        add_flagged(&mut mp, &own, 5, true, true, true);
        assert_eq!(flags_of(&mp, own.as_bytes()), (true, true, true));
        // FR33 Case 2: a non-own Deferred arrival admits for some draw among
        // the non-own Deferred entries and itself.
        let other = sample_node_transfer(0, 3, 999);
        let admitted = (0..64u64).any(|seed| {
            let mut mp = TestMempool::new_for_test(seed, 42);
            fill(&mut mp);
            let tx = TransactionView::from_bytes(other.as_bytes()).unwrap();
            matches!(mp.try_add(tx, 5, true, false, true), AddResult::Admitted)
                && flags_of(&mp, other.as_bytes()) == (true, false, true)
        });
        assert!(admitted);
    }

    /// DEC-374: `mark_verified_where` sets the bit on the matching entries
    /// only, Deferred or not, moves nothing and counts only new bits.
    #[test]
    fn mark_verified_where_sets_only_the_matching_bits() {
        let mut mp = TestMempool::new_for_test(0x1234, 42);
        let a = sample_node_transfer(0, 1, 100);
        let b = sample_node_transfer(0, 1, 200);
        add_flagged(&mut mp, &a, 5, false, false, false);
        add_flagged(&mut mp, &b, 5, true, false, true);
        let before = starts(&mp);
        let target = b.as_bytes();
        assert_eq!(mp.mark_verified_where(|tx| tx.as_bytes() == target), 1);
        assert_eq!(flags_of(&mp, b.as_bytes()), (true, true, true));
        assert_eq!(flags_of(&mp, a.as_bytes()), (false, false, false));
        assert_eq!(
            mp.mark_verified_where(|tx| tx.as_bytes() == target),
            0,
            "already set"
        );
        assert_eq!(starts(&mp), before, "nothing moved");
    }

    // ============ Story 7.8 tests (DEC-383, DEC-394) ============

    /// Entries per FR33 victim class, in eviction order: ND, NO, OD, OO.
    fn class_counts<const C: usize, const E: usize>(mp: &Mempool<C, E>) -> [usize; 4] {
        STAGES.map(|(own, deferred)| mp.count_in(own, deferred))
    }

    /// A full pool of two entries per class (`TEST_MAX_ENTRIES = 8`): ND by
    /// node #1, NO by node #2, OD and OO by the local node #42.
    fn two_per_class(seed: u64) -> TestMempool {
        let mut mp = TestMempool::new_for_test(seed, 42);
        for (k, (initializer, deferred)) in [(1, true), (2, false), (42, true), (42, false)]
            .into_iter()
            .enumerate()
        {
            for i in 0..2u64 {
                let nt = sample_node_transfer(0, initializer, 100 + 10 * k as u64 + i);
                add_flagged(&mut mp, &nt, 5, deferred, false, false);
            }
        }
        assert_eq!(class_counts(&mp), [2, 2, 2, 2]);
        mp
    }

    /// Every field of every slot, plus the totals.
    type Pool = (
        [Option<(u32, u32, u32, u64, bool, bool, bool, bool)>; TEST_MAX_ENTRIES],
        u32,
        u16,
    );

    fn pool(mp: &TestMempool) -> Pool {
        (
            core::array::from_fn(|i| {
                mp.index[i].map(|e| {
                    (
                        e.start,
                        e.length,
                        e.hash_crc32,
                        e.transaction_fee,
                        e.is_deferred,
                        e.is_verified,
                        e.is_scan_pending,
                        e.is_own,
                    )
                })
            }),
            mp.byte_usage(),
            mp.entry_count(),
        )
    }

    fn arrive(mp: &mut TestMempool, nt: &NodeTransfer, deferred: bool) -> AddResult {
        let tx = TransactionView::from_bytes(nt.as_bytes()).unwrap();
        mp.try_add(tx, 5, deferred, false, false)
    }

    /// AC2: an ordinary non-own arrival takes a non-own Deferred entry first,
    /// without joining that draw, so it is never refused while one remains.
    #[test]
    fn an_ordinary_arrival_evicts_non_own_deferred_first() {
        for seed in 0..64u64 {
            let mut mp = two_per_class(seed);
            for n in 0..2usize {
                let nt = sample_node_transfer(0, 3, 9000 + n as u64);
                assert!(matches!(arrive(&mut mp, &nt, false), AddResult::Admitted));
                assert_eq!(class_counts(&mp), [1 - n, 3 + n, 2, 2]);
                check_invariant(&mp);
            }
        }
    }

    /// AC2: with no non-own entry left, an ordinary non-own arrival draws the
    /// own Deferred entries before any own ordinary one, and joins the draw.
    #[test]
    fn an_ordinary_arrival_meets_own_deferred_before_own_ordinary() {
        let (mut admitted, mut refused) = (false, false);
        for seed in 0..64u64 {
            let mut mp = TestMempool::new_for_test(seed, 42);
            for i in 0..TEST_MAX_ENTRIES as u64 {
                let nt = sample_node_transfer(0, 42, 100 + i);
                add_flagged(&mut mp, &nt, 5, i < 2, false, false);
            }
            let nt = sample_node_transfer(0, 3, 9000);
            match arrive(&mut mp, &nt, false) {
                AddResult::Admitted => {
                    admitted = true;
                    assert_eq!(class_counts(&mp), [0, 1, 1, 6]);
                }
                AddResult::Rejected => {
                    refused = true;
                    assert_eq!(class_counts(&mp), [0, 0, 2, 6]);
                }
            }
        }
        assert!(
            admitted && refused,
            "the arrival takes part in the own-class draws"
        );
    }

    /// AC3: a non-own Deferred arrival never displaces an ordinary or own
    /// entry; with no non-own Deferred entry it is refused without a draw.
    #[test]
    fn a_deferred_arrival_without_non_own_deferred_is_refused() {
        for seed in 0..64u64 {
            let mut mp = TestMempool::new_for_test(seed, 42);
            for i in 0..TEST_MAX_ENTRIES as u64 {
                let initializer = if i % 2 == 0 { 2 } else { 42 };
                let nt = sample_node_transfer(0, initializer, 100 + i);
                add_flagged(&mut mp, &nt, 5, i % 4 == 1, false, false);
            }
            assert_eq!(class_counts(&mp)[0], 0);
            let before = pool(&mp);
            let junk = sample_node_transfer(0, 3, 9000);
            assert!(matches!(arrive(&mut mp, &junk, true), AddResult::Rejected));
            assert_eq!(pool(&mp), before, "nothing evicted");
            // No draw was spent: the stream matches an untouched twin's.
            let mut twin = TestMempool::new_for_test(seed, 42);
            assert_eq!(mp.prng.next_u64(), twin.prng.next_u64());
        }
    }

    /// AC3, by bytes: a byte-full pool with free slots and no non-own
    /// Deferred entry refuses a Deferred arrival and stays as it was.
    #[test]
    fn a_deferred_arrival_into_a_byte_full_pool_is_refused() {
        const BYTES: usize = MAX_BLOCK_SIZE;
        let mut mp: Mempool<BYTES, 64> = Mempool::new_for_test(0x78, 42);
        for i in 0..(BYTES / NODE_TRANSFER_SIZE) as u64 {
            let nt = sample_node_transfer(0, 2, 100 + i);
            let tx = TransactionView::from_bytes(nt.as_bytes()).unwrap();
            assert!(matches!(
                mp.try_add(tx, 5, false, false, false),
                AddResult::Admitted
            ));
        }
        let (count, bytes) = (mp.entry_count(), mp.byte_usage());
        assert!((count as usize) < 64, "slots are free; bytes are not");
        let junk = sample_node_transfer(0, 3, 9000);
        let tx = TransactionView::from_bytes(junk.as_bytes()).unwrap();
        assert!(matches!(
            mp.try_add(tx, 5, true, false, false),
            AddResult::Rejected
        ));
        assert_eq!((mp.entry_count(), mp.byte_usage()), (count, bytes));
        // No draw was spent (AC3): the stream matches an untouched twin's.
        let mut twin: Mempool<BYTES, 64> = Mempool::new_for_test(0x78, 42);
        assert_eq!(mp.prng.next_u64(), twin.prng.next_u64());
    }

    /// AC3: a non-own Deferred arrival draws among the non-own Deferred
    /// entries and itself only — refused for some seed, admitted for another.
    #[test]
    fn a_deferred_arrival_draws_only_among_non_own_deferred() {
        let (mut admitted, mut refused) = (false, false);
        for seed in 0..64u64 {
            let mut mp = two_per_class(seed);
            let junk = sample_node_transfer(0, 3, 9000);
            match arrive(&mut mp, &junk, true) {
                AddResult::Admitted => admitted = true,
                AddResult::Rejected => refused = true,
            }
            assert_eq!(
                class_counts(&mp),
                [2, 2, 2, 2],
                "an ND entry for another at most"
            );
            check_invariant(&mp);
        }
        assert!(admitted && refused);
    }

    /// AC4: an own arrival, Deferred or not, is always admitted and drains
    /// the classes in order, never drawing itself.
    #[test]
    fn an_own_arrival_drains_the_classes_in_order() {
        for seed in 0..32u64 {
            // Ordinary own arrivals: ND, then NO, then OD, then OO.
            let mut mp = two_per_class(seed);
            let expected = [
                [1, 2, 2, 3],
                [0, 2, 2, 4],
                [0, 1, 2, 5],
                [0, 0, 2, 6],
                [0, 0, 1, 7],
                [0, 0, 0, 8],
                [0, 0, 0, 8],
            ];
            for (n, counts) in expected.iter().enumerate() {
                let nt = sample_node_transfer(0, 42, 9000 + n as u64);
                assert!(matches!(arrive(&mut mp, &nt, false), AddResult::Admitted));
                assert_eq!(&class_counts(&mp), counts, "seed {seed}, arrival {n}");
            }
            // Deferred own arrivals: ND, then NO, then OD. Each arrival
            // refills OD, so in this slot-limited pool OO is never reached;
            // the byte-limited test below crosses into OO.
            let mut mp = two_per_class(seed);
            let expected = [
                [1, 2, 3, 2],
                [0, 2, 4, 2],
                [0, 1, 5, 2],
                [0, 0, 6, 2],
                [0, 0, 6, 2],
            ];
            for (n, counts) in expected.iter().enumerate() {
                let nt = sample_node_transfer(0, 42, 9000 + n as u64);
                assert!(matches!(arrive(&mut mp, &nt, true), AddResult::Admitted));
                assert_eq!(&class_counts(&mp), counts, "seed {seed}, arrival {n}");
            }
            check_invariant(&mp);
        }
    }

    /// AC4, by bytes: an own arrival that needs several evictions takes them
    /// in class order — no entry of a later class goes while one of an
    /// earlier class is left.
    #[test]
    fn a_large_own_arrival_evicts_across_classes_in_order() {
        const BYTES: usize = MAX_BLOCK_SIZE;
        let fit = BYTES / NODE_TRANSFER_SIZE;
        let mut big = ComplexTransaction::new(0);
        assert!(
            big.add_balance_input(0, 42, 1_000_000, 0, &[0; SIGNATURE_SIZE])
                .is_ok()
        );
        for receiver in 0..40 {
            assert!(big.add_balance_output(receiver, 1).is_ok());
        }
        for seed in 0..32u64 {
            let mut mp: Mempool<BYTES, 64> = Mempool::new_for_test(seed, 42);
            for i in 0..fit as u64 {
                // Two entries each of ND, NO and OD, then own ordinary ones.
                let (initializer, deferred) = match i {
                    0 | 1 => (1, true),
                    2 | 3 => (2, false),
                    4 | 5 => (42, true),
                    _ => (42, false),
                };
                let nt = sample_node_transfer(0, initializer, 100 + i);
                let tx = TransactionView::from_bytes(nt.as_bytes()).unwrap();
                assert!(matches!(
                    mp.try_add(tx, 5, deferred, false, false),
                    AddResult::Admitted
                ));
            }
            let tx = TransactionView::from_bytes(big.as_bytes()).unwrap();
            assert!(matches!(
                mp.try_add(tx, 5, false, false, false),
                AddResult::Admitted
            ));
            let evicted = fit + 1 - mp.entry_count() as usize;
            assert!(evicted >= 3, "the arrival crosses at least one class");
            let mut want = [2, 2, 2, fit - 6];
            let mut rest = evicted;
            for class in want.iter_mut() {
                let take = rest.min(*class);
                *class -= take;
                rest -= take;
            }
            want[3] += 1; // the arrival: own ordinary
            assert_eq!(class_counts(&mp), want, "seed {seed}");
        }
    }

    /// The ratified rationale: a flood of free Deferred junk never reduces
    /// the ordinary entries, and an ordinary arrival still gets in.
    #[test]
    fn a_junk_flood_never_displaces_an_ordinary_entry() {
        let mut mp = TestMempool::new_for_test(0x78, 42);
        for i in 0..4u64 {
            add_flagged(
                &mut mp,
                &sample_node_transfer(0, 2, 100 + i),
                5,
                false,
                false,
                false,
            );
        }
        for i in 0..200u64 {
            let junk = sample_node_transfer(0, 3, 10_000 + i);
            let _ = arrive(&mut mp, &junk, true);
            assert_eq!(class_counts(&mp)[1], 4, "flood arrival {i}");
            check_invariant(&mp);
        }
        assert_eq!(class_counts(&mp), [4, 4, 0, 0]);
        let real = sample_node_transfer(0, 2, 99_999);
        assert!(matches!(arrive(&mut mp, &real, false), AddResult::Admitted));
        assert_eq!(class_counts(&mp), [3, 5, 0, 0]);
    }

    /// AC6 (FR63, DEC-090): the same seed and calls, all four arrival kinds,
    /// give the same pool on two instances.
    #[test]
    fn class_eviction_is_deterministic() {
        let run = |seed: u64| {
            let mut mp = two_per_class(seed);
            for i in 0..24u64 {
                let initializer = if i % 3 == 0 { 42 } else { 3 + i as u32 };
                let nt = sample_node_transfer(0, initializer, 50_000 + i);
                let _ = arrive(&mut mp, &nt, i % 2 == 0);
            }
            pool(&mp)
        };
        assert_eq!(run(0xBEEF), run(0xBEEF));
        assert_ne!(run(0xBEEF), run(0xF00D), "different seeds draw differently");
    }

    /// A big complex transaction: one balance input by `initializer`, then
    /// `outputs` balance outputs to nodes 0.. (never the local node #42).
    fn big_complex(initializer: u32, outputs: u32, salt: u64) -> ComplexTransaction {
        let mut cx = ComplexTransaction::new(0);
        assert!(
            cx.add_balance_input(0, initializer, 1_000_000 + salt, 0, &[0; SIGNATURE_SIZE])
                .is_ok()
        );
        for receiver in 0..outputs {
            assert!(cx.add_balance_output(receiver, 1).is_ok());
        }
        cx
    }

    /// A byte-full pool of transfers: `classes[k]` entries of class `k`
    /// (ND, NO, OD, OO) first, then non-own ordinary ones.
    fn byte_full(seed: u64, classes: [usize; 4]) -> Mempool<MAX_BLOCK_SIZE, 64> {
        let mut mp: Mempool<MAX_BLOCK_SIZE, 64> = Mempool::new_for_test(seed, 42);
        let fit = MAX_BLOCK_SIZE / NODE_TRANSFER_SIZE;
        let mut kinds = STAGES
            .iter()
            .zip(classes)
            .flat_map(|(&(own, deferred), n)| core::iter::repeat_n((own, deferred), n));
        for i in 0..fit as u64 {
            let (own, deferred) = kinds.next().unwrap_or((false, false));
            let nt = sample_node_transfer(0, if own { 42 } else { 2 }, 100 + i);
            let tx = TransactionView::from_bytes(nt.as_bytes()).unwrap();
            assert!(matches!(
                mp.try_add(tx, 5, deferred, false, false),
                AddResult::Admitted
            ));
        }
        mp
    }

    /// DEC-394: a non-own Deferred arrival that needs more bytes than the
    /// non-own Deferred entries hold evicts them as it goes and is refused;
    /// the evictions stand, and no other class is touched.
    #[test]
    fn a_refused_deferred_arrival_keeps_its_evictions() {
        let junk = big_complex(3, 40, 0);
        let mut emptied = false;
        for seed in 0..64u64 {
            let mut mp = byte_full(seed, [2, 0, 0, 0]);
            let before = class_counts(&mp);
            let tx = TransactionView::from_bytes(junk.as_bytes()).unwrap();
            assert!(matches!(
                mp.try_add(tx, 5, true, false, false),
                AddResult::Rejected
            ));
            let after = class_counts(&mp);
            assert_eq!(after[1..], before[1..], "only non-own Deferred entries go");
            emptied |= after[0] == 0;
            check_invariant(&mp);
        }
        assert!(
            emptied,
            "for some seed every non-own Deferred entry went first"
        );
    }

    /// DEC-082 / DEC-394: an ordinary non-own arrival that evicts the
    /// non-own Deferred entries and is then drawn in a later class is
    /// refused with those evictions standing.
    #[test]
    fn an_ordinary_arrival_drawn_later_keeps_its_evictions() {
        let arrival = big_complex(3, 40, 1);
        let mut drawn_after_nd = false;
        for seed in 0..64u64 {
            let mut mp = byte_full(seed, [1, 0, 0, 0]);
            let tx = TransactionView::from_bytes(arrival.as_bytes()).unwrap();
            if matches!(mp.try_add(tx, 5, false, false, false), AddResult::Rejected) {
                drawn_after_nd |= class_counts(&mp)[0] == 0;
            }
        }
        assert!(drawn_after_nd);
    }

    /// AC4 by bytes for an own Deferred arrival: one arrival needing several
    /// evictions takes them in class order and is admitted.
    #[test]
    fn a_large_own_deferred_arrival_evicts_across_classes_in_order() {
        let own = big_complex(42, 40, 2); // own by its balance input (DEC-395)
        let fit = MAX_BLOCK_SIZE / NODE_TRANSFER_SIZE;
        for seed in 0..32u64 {
            let mut mp = byte_full(seed, [1, 1, 1, fit - 3]);
            let tx = TransactionView::from_bytes(own.as_bytes()).unwrap();
            assert!(matches!(
                mp.try_add(tx, 5, true, false, false),
                AddResult::Admitted
            ));
            let evicted = fit + 1 - mp.entry_count() as usize;
            assert!(evicted >= 4, "the arrival reaches own ordinary entries");
            let mut want = [1, 1, 1, fit - 3];
            let mut rest = evicted;
            for class in want.iter_mut() {
                let take = rest.min(*class);
                *class -= take;
                rest -= take;
            }
            want[2] += 1; // the arrival: own Deferred
            assert_eq!(class_counts(&mp), want, "seed {seed}");
        }
    }

    /// DEC-395: a Deferred arrival is own only by a signer relation — a
    /// balance output to the local node makes it non-own, so it displaces
    /// only non-own Deferred entries; FR15's promotion restores the full
    /// class.
    #[test]
    fn a_deferred_arrival_is_own_only_by_a_signer_relation() {
        let mut paid = ComplexTransaction::new(0);
        assert!(paid.add_utxo_input(7, 0, 50, &[0; SIGNATURE_SIZE]).is_ok());
        assert!(paid.add_balance_output(42, 50).is_ok());
        let view = TransactionView::from_bytes(paid.as_bytes()).unwrap();
        assert!(is_own_transaction(&view, 42, true));
        assert!(!is_own_transaction(&view, 42, false));
        // Into a full pool without non-own Deferred entries it is refused.
        let mut mp = TestMempool::new_for_test(0x95, 42);
        for (i, (initializer, deferred)) in [(2, false); 4]
            .into_iter()
            .chain([(42, true); 2])
            .chain([(42, false); 2])
            .enumerate()
        {
            let nt = sample_node_transfer(0, initializer, 100 + i as u64);
            add_flagged(&mut mp, &nt, 5, deferred, false, false);
        }
        assert_eq!(class_counts(&mp), [0, 4, 2, 2]);
        let tx = TransactionView::from_bytes(paid.as_bytes()).unwrap();
        assert!(matches!(
            mp.try_add(tx, 5, true, false, false),
            AddResult::Rejected
        ));
        // Admitted with room, it is stored non-own; promotion makes it own.
        let mut mp = TestMempool::new_for_test(0x95, 42);
        let tx = TransactionView::from_bytes(paid.as_bytes()).unwrap();
        assert!(matches!(
            mp.try_add(tx, 5, true, false, false),
            AddResult::Admitted
        ));
        assert_eq!(class_counts(&mp), [1, 0, 0, 0]);
        mp.settle_deferred(0, false, false);
        assert_eq!(
            class_counts(&mp),
            [1, 0, 0, 0],
            "still Deferred: still non-own"
        );
        mp.settle_deferred(0, true, false);
        assert_eq!(
            class_counts(&mp),
            [0, 0, 0, 1],
            "promoted: the full DEC-081 class"
        );
        // An ordinary arrival keeps the receiver relation (DEC-081).
        let mut mp = TestMempool::new_for_test(0x95, 42);
        let tx = TransactionView::from_bytes(paid.as_bytes()).unwrap();
        assert!(matches!(
            mp.try_add(tx, 5, false, false, false),
            AddResult::Admitted
        ));
        assert_eq!(class_counts(&mp), [0, 0, 0, 1]);
    }

    /// This thread's log lines while `run` runs; none without the `logging`
    /// feature.
    fn heard(run: impl FnOnce()) -> std::vec::Vec<std::string::String> {
        std::thread_local! {
            static LINES: core::cell::RefCell<std::vec::Vec<std::string::String>> =
                const { core::cell::RefCell::new(std::vec::Vec::new()) };
        }
        #[cfg(feature = "logging")]
        {
            struct Capture;
            impl log::Log for Capture {
                fn enabled(&self, _: &log::Metadata) -> bool {
                    true
                }
                fn log(&self, record: &log::Record) {
                    let line = std::format!("{} {}", record.level(), record.args());
                    LINES.with(|lines| lines.borrow_mut().push(line));
                }
                fn flush(&self) {}
            }
            let _ = log::set_logger(&Capture);
            log::set_max_level(log::LevelFilter::Trace);
        }
        LINES.with(|lines| lines.borrow_mut().clear());
        run();
        LINES.with(|lines| lines.take())
    }

    /// `lines` in a build with records, none in one without.
    fn records(lines: &[std::string::String]) -> &[std::string::String] {
        if cfg!(feature = "logging") {
            lines
        } else {
            &[]
        }
    }

    fn hex(hash: &[u8]) -> std::string::String {
        hash.iter().map(|b| std::format!("{b:02x}")).collect()
    }

    /// FR64: an eviction names the entry that goes, by its own hash, once; a
    /// removal by the blockchain and a refused arrival name none.
    #[test]
    fn an_eviction_names_its_victim() {
        let mut mp = TestMempool::new_for_test(1, 42);
        let mut held = std::vec::Vec::new();
        let mut evictions = 0;
        for i in 0..40u64 {
            // Every other one is this node's, so arrivals are refused too.
            let tx = sample_node_transfer(0, if i % 2 == 0 { 42 } else { 1 }, 100 + i);
            let view = TransactionView::from_bytes(tx.as_bytes()).expect("parses");
            let before = held.clone();
            let lines = heard(|| {
                let _ = try_add_test_tx(&mut mp, view, false);
            });
            held = mp.entries_iter().map(|tx| tx.hash()).collect();
            let gone: std::vec::Vec<_> = before
                .iter()
                .filter(|hash| !held.contains(hash))
                .map(|hash| {
                    std::format!(
                        "DEBUG tx-state tx={} change=evicted cause=capacity block=none",
                        hex(hash)
                    )
                })
                .collect();
            evictions += gone.len();
            assert_eq!(lines, records(&gone), "arrival {i}");
        }
        assert!(evictions > 3, "the pool was under pressure: {evictions}");
        assert!(heard(|| assert!(mp.remove_where(|_| true) > 0)).is_empty());
    }
}
