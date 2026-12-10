//! Field-independent coordinate mappings produced by code operations.
//!
//! Puncturing, shortening, and permuting change which coordinates survive
//! and in what order. Each operation reports its new code together with a
//! [`CoordinateMap`] recording the retained-coordinate correspondence, so a
//! caller never has to infer how message bases or symbol positions moved.
//! This module needs no matrix feature and no dimension knowledge: it maps
//! coordinates only.
//!
//! # Conventions
//!
//! - `new_to_old()` is the authoritative mapping: retained coordinate `j` of
//!   the new geometry is old coordinate `new_to_old()[j]`.
//! - Index misuse — out-of-range coordinates, repeated coordinates, wrong
//!   buffer lengths — is structural: constructors and transfers panic naming
//!   the operation and the offending operand.
//! - [`CoordinateMap::scatter_into`] writes zero at every old position the
//!   map does not retain, which is exactly the embedding shortening uses.

use alloc::vec::Vec;

use fgf::{Elem, Field};

/// A validated retained-coordinate correspondence between an old code
/// geometry and a new one.
///
/// The map records, for every coordinate `j` of the new geometry, the old
/// coordinate it came from via [`new_to_old`](Self::new_to_old), together
/// with the original length. It is produced by the policy constructors
/// ([`puncture`](Self::puncture), [`shorten`](Self::shorten),
/// [`permute`](Self::permute), [`identity`](Self::identity)) and by the
/// coordinate operations on matrix-backed codes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoordinateMap {
    retained: Vec<usize>,
    old_length: usize,
}

impl CoordinateMap {
    /// The validated retained-coordinate map from an original geometry:
    /// retained coordinate `j` takes old coordinate `new_to_old[j]`.
    ///
    /// This is the general constructor every policy constructor builds on:
    /// entries may name any subset in any order. Out-of-range or repeated
    /// coordinates are structural misuse and panic with context.
    ///
    /// # Panics
    ///
    /// Panics when an entry of `new_to_old` is at or above
    /// `original_length`, or when an entry repeats.
    #[must_use]
    pub fn new(original_length: usize, new_to_old: Vec<usize>) -> Self {
        validate_coordinates("CoordinateMap::new", &new_to_old, original_length);
        Self {
            retained: new_to_old,
            old_length: original_length,
        }
    }

    /// The map that retains every coordinate in ascending order.
    #[must_use]
    pub fn identity(old_length: usize) -> Self {
        Self::new(old_length, (0..old_length).collect())
    }

    /// The map of keeping exactly the coordinates named by `keep`, in the
    /// caller's given order.
    ///
    /// # Panics
    ///
    /// Panics when any entry of `keep` is at or above `old_length`, or when
    /// an entry repeats.
    #[must_use]
    pub fn puncture(keep: &[usize], old_length: usize) -> Self {
        validate_coordinates("CoordinateMap::puncture", keep, old_length);
        Self::new(old_length, keep.to_vec())
    }

    /// The map of removing exactly the coordinates named by `removed`; the
    /// retained coordinates are the complement in ascending order. The
    /// removal list may be given in any order.
    ///
    /// # Panics
    ///
    /// Panics when any entry of `removed` is at or above `old_length`, or
    /// when an entry repeats.
    ///
    /// # Examples
    ///
    /// ```
    /// use linear_code::operations::CoordinateMap;
    ///
    /// // Puncturing keeps the caller's ordered selection.
    /// let kept = CoordinateMap::puncture(&[3, 0, 2], 5);
    /// assert_eq!(kept.new_to_old(), &[3, 0, 2]);
    /// assert_eq!(kept.new_length(), 3);
    ///
    /// // Shortening removes; the complement stays ascending regardless of
    /// // the removal list's order.
    /// let removed_map = CoordinateMap::shorten(&[2, 4], 5);
    /// assert_eq!(removed_map.new_to_old(), &[0, 1, 3]);
    /// let unsorted = CoordinateMap::shorten(&[4, 2], 5);
    /// assert_eq!(unsorted.new_to_old(), removed_map.new_to_old());
    /// ```
    #[must_use]
    pub fn shorten(removed: &[usize], old_length: usize) -> Self {
        validate_coordinates("CoordinateMap::shorten", removed, old_length);
        let mut removed_sorted = removed.to_vec();
        removed_sorted.sort_unstable();
        let mut retained = Vec::with_capacity(old_length - removed_sorted.len());
        let mut next = 0usize;
        for &removed_coord in &removed_sorted {
            while next < removed_coord {
                retained.push(next);
                next += 1;
            }
            // `next == removed_coord` here; skip it.
            next += 1;
        }
        while next < old_length {
            retained.push(next);
            next += 1;
        }
        debug_assert_eq!(retained.len(), old_length - removed_sorted.len());
        Self::new(old_length, retained)
    }

    /// The map of a bijective coordinate reordering: retained coordinate
    /// `j` takes old coordinate `new_to_old[j]`.
    ///
    /// # Panics
    ///
    /// Panics unless `new_to_old` has exactly `old_length` entries, all
    /// below `old_length`, and all distinct — the structural form of a
    /// validated bijection.
    #[must_use]
    pub fn permute(new_to_old: &[usize], old_length: usize) -> Self {
        assert_eq!(
            new_to_old.len(),
            old_length,
            "CoordinateMap::permute: mapping has {} entries, expected a bijection on {} coordinates",
            new_to_old.len(),
            old_length
        );
        validate_coordinates("CoordinateMap::permute", new_to_old, old_length);
        Self::new(old_length, new_to_old.to_vec())
    }

    /// The length of the geometry the map leaves.
    #[must_use]
    pub const fn old_length(&self) -> usize {
        self.old_length
    }

    /// The length of the geometry the map produces: `retained.len()`.
    #[must_use]
    pub fn new_length(&self) -> usize {
        self.retained.len()
    }

    /// The retained coordinates in new-geometry order: new coordinate `j`
    /// is old coordinate `new_to_old()[j]`.
    #[must_use]
    pub fn new_to_old(&self) -> &[usize] {
        &self.retained
    }

    /// Copies the retained coordinates of `source` into `out`, preserving
    /// the map's order.
    ///
    /// # Panics
    ///
    /// Panics unless `source.len()` equals [`old_length`](Self::old_length)
    /// and `out.len()` equals [`new_length`](Self::new_length).
    pub fn gather_into<F: Field>(&self, source: &[Elem<F>], out: &mut [Elem<F>]) {
        assert_eq!(
            source.len(),
            self.old_length,
            "CoordinateMap::gather_into: source has length {}, expected the old length {}",
            source.len(),
            self.old_length
        );
        assert_eq!(
            out.len(),
            self.retained.len(),
            "CoordinateMap::gather_into: output has length {}, expected the new length {}",
            out.len(),
            self.retained.len()
        );
        for (slot, &old) in out.iter_mut().zip(&self.retained) {
            *slot = source[old];
        }
    }

    /// Places `source` at the retained old positions of `out`, writing zero
    /// at every old position the map does not retain.
    ///
    /// Zero-filling the removed positions is the embedding convention
    /// shortening relies on: a shortened codeword scatters back into the
    /// parent geometry as a codeword constrained to zero there.
    ///
    /// # Panics
    ///
    /// Panics unless `source.len()` equals [`new_length`](Self::new_length)
    /// and `out.len()` equals [`old_length`](Self::old_length).
    pub fn scatter_into<F: Field>(&self, source: &[Elem<F>], out: &mut [Elem<F>]) {
        assert_eq!(
            source.len(),
            self.retained.len(),
            "CoordinateMap::scatter_into: source has length {}, expected the new length {}",
            source.len(),
            self.retained.len()
        );
        assert_eq!(
            out.len(),
            self.old_length,
            "CoordinateMap::scatter_into: output has length {}, expected the old length {}",
            out.len(),
            self.old_length
        );
        out.fill(Elem::<F>::ZERO);
        for (&old, value) in self.retained.iter().zip(source) {
            out[old] = *value;
        }
    }
}

/// Validates that every index names a coordinate below `old_length` and that
/// no index repeats. Duplicate detection sorts one copy, keeping validation
/// linearithmic rather than quadratic. Shared by the constructors here and
/// by the matrix-backed coordinate operations, so every entry point panics
/// naming its own operation.
pub(crate) fn validate_coordinates(operation: &str, coordinates: &[usize], old_length: usize) {
    for (position, &coordinate) in coordinates.iter().enumerate() {
        assert!(
            coordinate < old_length,
            "{operation}: coordinate {coordinate} at position {position} is out of range for length {old_length}"
        );
    }
    let mut sorted = coordinates.to_vec();
    sorted.sort_unstable();
    for pair in sorted.windows(2) {
        assert_ne!(
            pair[0], pair[1],
            "{operation}: repeated coordinate {}",
            pair[0]
        );
    }
}
