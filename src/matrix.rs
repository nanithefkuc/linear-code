//! Matrix-backed reference representations over `gfm` (feature `matrix`).
//!
//! Two immutable presentations of a subspace live here, both retaining the
//! primary matrix plus exactly one cached `gfm` decomposition — never both a
//! dense `G` and `H`, and never a re-elimination per query:
//!
//! - [`DenseCode`] over [`gfm::dense::Matrix`] for every `fgf::FieldBuffer`
//!   field: odd prime fields, binary extensions with byte lanes, and the
//!   residue rows alike.
//! - [`BinaryCode`] over [`gfm::bits::BitMatrix`] for GF(2), with native
//!   bit-domain elimination (no dense conversion), a typed scalar seam over
//!   the canonical degree-one `fgf` field ([`Gf1`](crate::code::Gf1)), and explicitly named
//!   packed-bit entry points. One-byte symbols and packed bits are never
//!   confused: packed entry points take LSB-first packed buffers in the
//!   [`fgf::ops::bits`] layout, and [`word_to_packed`] / [`packed_to_word`]
//!   are the only typed-to-packed bridges.
//!
//! Both codes implement [`Code`](crate::code::Code),
//! [`Dimension`](crate::code::Dimension),
//! [`Membership`](crate::code::Membership), and
//! [`Syndrome`](crate::code::Syndrome) with explicit prepared workspaces
//! that are geometry-reusable across distinct same-geometry codes; stale
//! plan-bound temporary data is detected and overwritten before use, never
//! consulted. Encoding is a prepared capability:
//! [`DenseCode::systematic`] and [`BinaryCode::systematic`] materialize a
//! kept encoder plan for a requested information set, and endpoint results
//! of coordinate operations are returned as actual zero/full states.
//!
//! Every elimination in this module goes through `gfm`'s `Ple`,
//! `rref_into`, `right_kernel_into`, `solve_into`, and `inverse_into`; no
//! hand-written Gaussian elimination exists here. Right-kernel output is
//! column-oriented and is transposed explicitly wherever the row-generator
//! convention requires rows.

mod binary;
mod dense;

pub use binary::{
    BinaryCode, BinaryEncodeWorkspace, BinarySystematicEncoder, BinaryWorkspace, packed_to_word,
    packed_to_word_into, word_to_packed, word_to_packed_into,
};
pub use dense::{DenseCode, DenseEncodeWorkspace, DenseWorkspace, SystematicEncoder};
