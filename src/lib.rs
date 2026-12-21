//! `linear-code` — representations of linear codes and the capability
//! interfaces shared by family codecs and decoding engines.
//!
//! A linear code here is a subspace `C` of `F^n` over a finite field, with
//! every support dimension satisfying `0 <= k <= n`. The endpoints — the
//! zero code, the full ambient space, and length zero — are ordinary code
//! states, never exceptional errors. The dominant presentation convention is
//! the row generator: `G` holds basis rows and messages are row vectors,
//! `c = m·G`; a parity-check presentation `H` describes the same subspace by
//! membership `H·cᵀ = 0`, and may hold redundant or dependent rows, so its
//! stored row count is not `n - k`.
//!
//! The crate owns representations of that subspace, basic structural
//! operations, and the calling conventions used downstream. It does not
//! choose Reed–Solomon points, own family parameters, implement belief
//! propagation, or solve key equations; those live in consuming engines.
//!
//! # Module map
//!
//! Each exported item has exactly one canonical path, through one of five
//! facades. There are no root re-exports.
//!
//! | Module | Contents |
//! | --- | --- |
//! | [`code`] | The [`Code`](code::Code), [`Dimension`](code::Dimension), [`Membership`](code::Membership), [`Syndrome`](code::Syndrome), [`IncrementalSyndrome`](code::IncrementalSyndrome), and [`Encoder`](code::Encoder) capabilities; the [`ZeroCode`](code::ZeroCode), [`FullCode`](code::FullCode), and [`Closure`](code::Closure) endpoint/family states; and the canonical [`Gf1`](code::Gf1) binary field alias. Requires only `fgf`. |
//! | [`decode`] | The unsealed [`ErasureDecoder`](decode::ErasureDecoder) and [`UniqueDecoder`](decode::UniqueDecoder) interfaces; the settled list/soft designs are documented there as planned additive surface. This crate ships no decoding algorithm. |
//! | [`operations`] | The field-independent [`CoordinateMap`](operations::CoordinateMap) retained-coordinate mapping with gather/scatter helpers. |
//! | [`error`] | The [`CodeError`](error::CodeError) taxonomy for checked construction, plan preparation, and operation outcomes. |
//! | [`matrix`] | Feature `matrix`: the dense reference [`DenseCode`](matrix::DenseCode) over `gfm::dense` and the bit-packed [`BinaryCode`](matrix::BinaryCode) over `gfm::bits`, with duality, permutation, puncturing, shortening, information sets, and systematic encoder plans. |
//!
//! # Features
//!
//! - `matrix` (default-on): activates the optional `gfm` dependency and the
//!   dense/bit-packed reference presentations. Without it the crate supplies
//!   the capability interfaces, the endpoint codes, and coordinate maps
//!   only.
//! - `std` (default-on): forwards to `fgf` and, when present, `gfm`; gates
//!   the `std::error::Error` implementations.
//! - `simd` (default-on): implies `std` and forwards only to the lower
//!   owners. This crate owns no dispatch table or kernels.
//!
//! A no-default-features build is `no_std` plus `alloc`; a matrix-only
//! no-std build adds the structural implementations. The crate forbids
//! `unsafe` outright and carries no residue ledger.
//!
//! # Failure classification
//!
//! Wrong buffer lengths, invalid geometry, repeated or out-of-range
//! coordinate indices, and incompatible prepared-workspace states are
//! structural misuse: they panic naming the operation and the offending
//! operand. Mathematical data conditions — a nonorthogonal or rank-incomplete
//! `G`/`H` pair, a singular restricted generator for a correctly shaped
//! candidate information set, unrepresentable geometry — return
//! [`CodeError`](error::CodeError). Decoder interfaces turn insufficient or
//! inconsistent observations into associated error types chosen by the
//! implementation, leaving caller output unchanged. See each type's table.
//!
//! # Example
//!
//! The endpoint states need no matrices at all:
//!
//! ```
//! use fgf::Elem;
//! use linear_code::code::{Code, Dimension, FullCode, Gf1, Membership, ZeroCode};
//!
//! let zero = ZeroCode::<Gf1>::new(3);
//! assert_eq!(zero.length(), 3);
//! assert_eq!(zero.dimension(), 0);
//!
//! let mut ws = zero.membership_workspace().expect("endpoint workspaces are infallible");
//! assert!(zero.contains(&[Elem::<Gf1>::ZERO; 3], &mut ws).expect("infallible"));
//! assert!(!zero.contains(&[Elem::<Gf1>::ZERO, Elem::<Gf1>::ZERO, Elem::<Gf1>::ONE], &mut ws).unwrap());
//!
//! let full = FullCode::<Gf1>::new(3);
//! assert_eq!(full.dimension(), 3);
//! assert!(full.contains(&[Elem::<Gf1>::ONE; 3], &mut ws).unwrap());
//! ```
#![cfg_attr(doctest, doc = include_str!("../README.md"))]
#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
#![warn(clippy::pedantic)]
#![allow(clippy::module_name_repetitions)]

extern crate alloc;

pub mod code;
pub mod decode;
pub mod error;
pub mod operations;

#[cfg(feature = "matrix")]
pub mod matrix;
