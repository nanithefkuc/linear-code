# `linear-code` Unsafe Residue Ledger

Library code in `src/` enforces `#![forbid(unsafe_code)]` at the crate root and
owns zero `unsafe`: architecture-specific kernels live upstream in `fgf` and
`gfm`. The attribute covers `src/` and its in-module tests; `benches/` and
`examples/` contain no `unsafe` either.

The sole surviving `unsafe` residue in the repository is the trait-mandated
`GlobalAlloc` surface of a test-only allocator used to prove steady-state
zero-allocation guarantees. It forwards unchanged pointers and layouts to
`std::alloc::System` and only counts while the measuring test has armed it.
Any new `unsafe` requires a per-item `#[allow(unsafe_code)]`, an adjacent
`SINCE–THUS` safety proof, and an entry here.

| Where | Why unsafe remains |
| --- | --- |
| `tests/zero_alloc.rs`: `CountingAlloc` (`GlobalAlloc`) | Test-only allocation counter proving steady-state zero allocation for the `DenseCode`, `SystematicEncoder`, `BinaryCode`, and `BinarySystematicEncoder` workspace paths. Unchanged pointers and layouts forward to `std::alloc::System`; allocations and reallocations are counted only while the armed flag is set. |

`MIRI` is empty: the library owns no `unsafe`, so `just validate miri` reports
and skips.
