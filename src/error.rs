//! Checked-outcome taxonomy for construction, plan preparation, and
//! operations.
//!
//! Structural misuse — wrong buffer lengths, invalid geometry, repeated or
//! out-of-range coordinate indices, incompatible workspace states — does not
//! appear here: it panics with the operation and the offending operand, as
//! recorded in the classification table below. Data-dependent mathematical
//! conditions return [`CodeError`]; decoder implementations choose their own
//! associated error types for observation-dependent failure.
//!
//! | Condition | Outcome |
//! | --- | --- |
//! | `G` and `H` widths disagree | [`CodeError::WidthMismatch`] |
//! | Supplied `G·Hᵀ` has a nonzero entry | [`CodeError::NotOrthogonal`] |
//! | `rank(G) + rank(H) ≠ n` for a supplied pair | [`CodeError::RankSumMismatch`] |
//! | Geometry beyond the representable capacity | [`CodeError::Capacity`] |
//! | Correctly shaped candidate information set whose restricted generator is singular | [`CodeError::NotInformationSet`] |
//! | Wrong word/scale length, invalid index, duplicate coordinate, stale workspace geometry | Panic with context |
//! | Dependent generator rows, redundant or zero check rows | Valid presentation; exact rank is computed only by dimension-bearing representations |

use core::fmt;

/// A checked mathematical outcome reported by construction, plan
/// preparation, or a code operation.
///
/// Every variant carries the values that describe its condition, so a
/// caller can report or recover without re-running the check. The enum is
/// `#[non_exhaustive]`: match with a wildcard arm.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum CodeError {
    /// A supplied generator/check pair disagrees on width: the number of
    /// coordinates (columns) differs between the two presentations.
    WidthMismatch {
        /// Columns of the supplied generator matrix.
        generator_cols: usize,
        /// Columns of the supplied check matrix.
        check_cols: usize,
    },
    /// A supplied `G`/`H` pair is not orthogonal: some `G·Hᵀ` entry is
    /// nonzero. Orthogonality alone never establishes an exact pair; the
    /// rank sum is checked separately.
    NotOrthogonal {
        /// First violating generator row index.
        row: usize,
        /// First violating check row index.
        col: usize,
    },
    /// A supplied `G`/`H` pair is orthogonal but its ranks do not sum to
    /// the code length, so the presentations do not describe an exact pair.
    RankSumMismatch {
        /// Rank found for the generator presentation.
        generator_rank: usize,
        /// Rank found for the check presentation.
        check_rank: usize,
        /// The shared coordinate count `n`.
        length: usize,
    },
    /// The requested matrix geometry cannot be represented. Carries the
    /// rejected shape; the underlying `gfm` capacity condition is mirrored
    /// as plain data rather than wrapped.
    Capacity {
        /// Requested row count.
        rows: usize,
        /// Requested column count.
        cols: usize,
    },
    /// A correctly shaped candidate information set restricts to a singular
    /// generator submatrix, so it is not an information set. The candidate
    /// had exactly `k` distinct in-range coordinates; only its algebraic
    /// content failed.
    NotInformationSet,
}

impl fmt::Display for CodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WidthMismatch {
                generator_cols,
                check_cols,
            } => write!(
                f,
                "generator and check presentations disagree on width: {generator_cols} vs {check_cols} columns"
            ),
            Self::NotOrthogonal { row, col } => {
                write!(
                    f,
                    "generator row {row} is not orthogonal to check row {col}"
                )
            }
            Self::RankSumMismatch {
                generator_rank,
                check_rank,
                length,
            } => write!(
                f,
                "ranks {generator_rank} + {check_rank} do not sum to the length {length}"
            ),
            Self::Capacity { rows, cols } => {
                write!(
                    f,
                    "matrix geometry ({rows}, {cols}) exceeds the representable capacity"
                )
            }
            Self::NotInformationSet => {
                write!(
                    f,
                    "the selected coordinates are not an information set: the restricted generator is singular"
                )
            }
        }
    }
}

impl core::error::Error for CodeError {}

#[cfg(feature = "matrix")]
impl From<gfm::CapacityError> for CodeError {
    fn from(error: gfm::CapacityError) -> Self {
        Self::Capacity {
            rows: error.rows,
            cols: error.cols,
        }
    }
}
