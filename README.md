> [!WARNING]
> This library was made with the help of AI. While the library has tests
> to check for regressions, things can break. Audit the code yourself, or with
> your own agent before using.

# linear-code — Linear Code Representations and Capability Interfaces

`linear-code` treats a linear code as a subspace `C` of `F^n` over a finite
field and owns the representations of that subspace plus the capability
interfaces shared by family codecs and decoding engines: code description,
exact dimension, fallible membership and syndrome queries against caller
prepared workspaces, encoding plans, hard decoder calling conventions, and
generic coordinate operations. The zero code, the full ambient space, and
length zero are ordinary states, never exceptional errors. Dense and
bit-packed reference presentations live behind the `matrix` feature; no
decoding algorithm ships in this crate — family codecs and engines own the
mathematics.

The dominant presentation convention is the row generator: `G` holds basis
rows, messages are row vectors, `c = m·G`. A parity-check presentation `H`
describes the same subspace by membership `H·cᵀ = 0` and may hold redundant
or dependent rows, so its stored row count is not `n - k`.

## Installation

The minimum supported Rust version is 1.93, edition 2024:

```toml
[dependencies]
linear-code = "=0.1.0"
fgf = "=4.4.0"
```

The exact pins keep one compatible `fgf` identity resolving across the
ecosystem consumers; enabling the `matrix` feature additionally resolves
`gfm = "=2.2.2"`. Setting `default-features = false` on every dependency
selects the `no_std` plus `alloc` surface.

## Modules

Each exported item has exactly one canonical path through one of five
facades; there are no root re-exports.

| Module | Contents |
| --- | --- |
| `code` | `Code`, `Dimension`, `Membership`, `Syndrome`, `Encoder`; `ZeroCode`, `FullCode`, `Closure` |
| `decode` | `ErasureDecoder`, `UniqueDecoder` interfaces (no algorithms) |
| `operations` | `CoordinateMap` retained-coordinate mappings with gather/scatter |
| `error` | `CodeError`, the checked-outcome taxonomy |
| `matrix` | `DenseCode` (dense `gfm`), `BinaryCode` (bit-packed `gfm`), systematic encoder plans |

## Features

- `matrix` (default-on): dense and bit-packed reference codes over `gfm`.
  Without it, the crate supplies the capability interfaces, the endpoint
  codes, and coordinate maps only — a sparse consumer can answer membership
  with no dimension knowledge and no matrix anywhere.
- `std` (default-on): forwards to `fgf` and, when present, `gfm`.
- `simd` (default-on): implies `std` and forwards only to the lower owners;
  this crate owns no kernels or dispatch tables.

## Failure classification

Structural misuse — wrong buffer lengths, repeated or out-of-range
coordinates, incompatible workspace geometry — panics with the operation and
the offending operand. Mathematical data conditions return `CodeError`:
nonorthogonal or rank-incomplete `G`/`H` pairs, singular candidate
information sets, unrepresentable geometry. Decoder implementations turn
insufficient or inconsistent observations into their own associated errors
and leave caller output unchanged on failure.

## Example

```rust
use fgf::{Elem, FiniteField};
use linear_code::code::{Code, Dimension, FullCode, Membership, ZeroCode};

type Gf2 = FiniteField<2, 1>;

let zero = ZeroCode::<Gf2>::new(3);
assert_eq!(zero.dimension(), 0);
let full = FullCode::<Gf2>::new(3);
assert_eq!(full.dimension(), 3);
```

With the `matrix` feature, a dense code checks membership through a prepared
workspace and encodes through a kept systematic plan:

```rust
# #[cfg(feature = "matrix")] {
use fgf::{Elem, FiniteField};
use gfm::dense::Matrix;
use linear_code::code::{Code, Dimension, Encoder, Membership};
use linear_code::matrix::DenseCode;

type Gf5 = FiniteField<5, 1>;

let mut generator = Matrix::<Gf5>::zeros(1, 3).unwrap();
for (col, value) in [1, 2, 3].into_iter().enumerate() {
    generator.set(0, col, Elem::<Gf5>::from_residue(value).unwrap());
}
let code = DenseCode::from_generator(generator).unwrap();
assert_eq!(code.dimension(), 1);

let information = code.default_information_set();
let plan = code.systematic(&information).unwrap();
let mut enc_ws = plan.encoder_workspace().unwrap();
let mut word = [Elem::<Gf5>::ZERO; 3];
plan.encode_into(&[Elem::<Gf5>::from_residue(4).unwrap()], &mut word, &mut enc_ws)
    .unwrap();
assert_eq!(word[0], Elem::<Gf5>::from_residue(4).unwrap());
# }
```

## License

MIT; see [`LICENSE`](LICENSE).
