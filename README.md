> **This repository has moved.** MoonBlokz is developed in one repository now: [moonblokz/moonblokz](https://github.com/moonblokz/moonblokz). The content of this one is in [`crates/moonblokz-mempool`](https://github.com/moonblokz/moonblokz/tree/main/crates/moonblokz-mempool), with its history. This copy is archived and no longer changes.

# moonblokz-mempool

Bounded, `no_std`, no-alloc MoonBlokz mempool — a compacted byte-buffer + fixed-size index that holds pending transactions within a fixed memory budget (FR30).

- `no_std`, no-alloc, embassy-free.
- Leaf crate: depends only on `moonblokz-chain-types` (for `TransactionView<'_>`) and `rand_xoshiro` (Story 2.2 eviction PRNG). **No** dependency on `moonblokz-blockchain`.
- `Mempool<COMPACT_BYTES, MAX_ENTRIES>` — defaults per architecture §5: `COMPACT_BYTES = 20160`, `MAX_ENTRIES = 128`. Node-roster capacity is owned by blockchain/vote, not the mempool storage contract.
- Index entries store `hash_crc32` (IEEE CRC32 over the `chain-types` canonical `TransactionView::hash()` value) as a no-alloc lookup/replenishment fingerprint, not CRC32 of serialized transaction bytes.
- Index entries also store `transaction_fee`, supplied at admission after blockchain validation has resolved any UTXO-backed complex fee.
- `top_after(cursor)` walks the ordinary entries in FR45 priority order without allocation; `choose_eligible` draws one at random among those a caller's predicate accepts (FR13, FR43).

Implementation tracked story-by-story in `_bmad-output/implementation-artifacts/sprint-status.yaml`.
