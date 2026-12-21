# AGENTS.md — `linear-code`

Crate-local operating guide for `linear-code` (shared ecosystem rules live in
root `AGENTS.md`, `RULES.md`, and `CONTRIBUTING.md`).

- **Unsafe residue ledger:** `UNSAFE.md` (library is `#![forbid(unsafe_code)]`)
- **Branch model & contribution rules:** `CONTRIBUTING.md`
- **Public measurements:** `BENCHMARKS.md`; git-ignored `bench-records/` holds captures
- **Tooling scripts & constants:** `scripts/common.sh` (`scripts/{api,bench,checks,coverage}.sh`)

---

## Scope & Tooling Quick Start

`linear-code` owns representations of linear codes as subspaces of `F^n` and
the capability interfaces consumed by family codecs and decoding engines.
Field arithmetic comes from `fgf`; dense and bit-packed elimination stay in
`gfm` (feature `matrix`). Decoding policy, family parameters, and candidate
selection stay in consuming crates — this crate ships interfaces and
reference representations, never decoding algorithms.

Run all build, test, and benchmark commands on a remote compute node (`U1`);
run `just --list` for the exact recipe surface:

- `just doctor` — verify required tools and MSRV (`1.93`, edition 2024).
- `just test [ARGS]` / `just test tiers` — host tests, or every tier in
  `scripts/common.sh`'s `TIERS`.
- `just validate` / `just validate <check>` — full PR gate or a single check
  (`lint`, `doc`, `deps`, `features`, `miri`, `coverage`, `api`, `msrv`,
  `cross`, `package`, `publish-dry`).
- `just api-update` — regenerate the committed `api/` inventory (only inside
  an authorized API change).
- `just bench <mode> [ARGS]` — crate benchmarks (pin to `ETALE_CORE` under
  `etale-bench` per `B2`); modes in `scripts/bench.sh`.

Normal `cargo` commands are fine for fast inner-loop work.

---

## Module Layout & Surface Invariants (`A1`, `A2`)

Flat layout, no `mod.rs`: `src/code.rs`, `src/decode.rs`, `src/error.rs`,
`src/operations.rs`, plus `src/matrix.rs` (feature-gated) with private
submodules `src/matrix/dense.rs` and `src/matrix/binary.rs`. Every exported
item has exactly one canonical path through the five public facades; there
are no root re-exports and no public sub-submodule paths.

- Capability traits (`Code`, `Dimension`, `Membership`, `Syndrome`,
  `IncrementalSyndrome`, `Encoder`) and the decoder traits (`ErasureDecoder`,
  `UniqueDecoder`) are unsealed by design: downstream families implement
  them. New traits must never require a Layer-4 codec type.
- The list/soft decoder designs live as documentation in `decode.rs` and are
  published only additively once real consumer fits compile against them;
  never ship a placeholder implementation for them.
- Endpoint states (`ZeroCode`, `FullCode`, `Closure` variants, and the
  endpoint kinds inside the matrix-backed codes) are explicit trivial
  states: no zero-row or zero-column matrix is ever decomposed, and length
  zero is the zero-code state.
- Row-generator convention throughout: `G` rows span the code, messages are
  row vectors, `c = m·G`; checks describe membership `H·cᵀ = 0` and keep
  their supplied order and redundancy, so `check_count` is the stored row
  count, not `n - k`.

---

## Error Classification (`A3`)

| Condition | Outcome |
| --- | --- |
| Wrong word/scale/message/output length, repeated or out-of-range coordinate, non-bijective permutation, incompatible workspace geometry or variant | Panic naming the operation and the offending operand |
| `G`/`H` widths disagree, nonorthogonal pair, ranks not summing to `n` | `error::CodeError::{WidthMismatch, NotOrthogonal, RankSumMismatch}` |
| Geometry beyond representable capacity | `error::CodeError::Capacity` (plain data, not a wrapped lower type) |
| Correctly shaped information-set candidate restricting to a singular generator | `error::CodeError::NotInformationSet` (data-dependent) |
| Dependent generator rows, redundant/zero check rows | Valid presentation; exact rank comes only from the cached decomposition |
| Insufficient or inconsistent observations in a decoder | The implementation's associated error; output unchanged |
| Allocation beyond the allocator's policy | The lower layers' documented infallible policy is preserved |

Endpoint and redundancy behavior is part of the public contract: zero codes
report identity checks (syndrome = word), full spaces report zero checks,
and coordinate operations return actual endpoint states with honest
dimensions — the old `k` is never silently pinned.

---

## Domain Invariants

- **One decomposition per presentation.** Each immutable code retains its
  primary matrix plus one cached `gfm` decomposition. Generator membership
  and syndrome queries prepare a derived check plan on demand from that
  decomposition, never another elimination.
- **Workspaces are geometry-reusable, never plan-stale.** An immutable derived
  check plan is keyed by reference-counted source identity: reuse never copies
  or compares the original matrix. Shape mismatches panic. Nonempty
  check presentations retain supplied rows at every rank and length.
- **Packed/typed seam discipline.** `BinaryCode`'s packed entry points take
  LSB-first buffers in the `fgf::ops::bits` layout; padding bits past the
  declared count are ignored and surplus output bytes are untouched. The
  typed seam uses `code::Gf1`, the canonical degree-one `fgf`
  presentation. The only typed↔packed bridges are `word_to_packed` and
  `packed_to_word`.
- **Ordering is documented, not inferred.** Default information sets are
  ascending: the decomposition's column rank profile for generator
  presentations, its complement for check presentations; systematic plans
  preserve the requested coordinate order (`output[I[j]] == message[j]`).
- **Dependencies & `no_std`:** three-component SemVer caret floors
  `fgf = "4.5.0"` and optional `gfm = "2.2.3"`;
  `default = ["std", "simd", "matrix"]` with `simd` implying `std` and
  forwarding only to the lower owners. Without defaults the crate is
  `no_std` + `alloc` with interfaces only.
