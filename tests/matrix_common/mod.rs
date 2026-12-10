//! Subspace-equality helpers shared by the matrix-backed test binaries.
//!
//! Equality compares *actual spans*, never presentation bytes: equal
//! dimensions plus mutual membership of every materialized generator row is
//! exactly subspace equality. Included only by tests gated on the `matrix`
//! feature.
#![allow(dead_code)]

use fgf::{Elem, FieldBuffer};
use linear_code::code::{Code, Dimension, Membership};
use linear_code::matrix::{BinaryCode, DenseCode};

/// Rows of a code's materialized generator, as typed words.
fn dense_rows<F: FieldBuffer>(code: &DenseCode<F>) -> Vec<Vec<Elem<F>>> {
    let generator = code.generator().expect("test generator materialization");
    (0..generator.rows())
        .map(|row| {
            (0..generator.cols())
                .map(|col| generator.get(row, col))
                .collect()
        })
        .collect()
}

/// Every word of `rows` lies in `code`.
fn all_contained<F: FieldBuffer>(rows: &[Vec<Elem<F>>], code: &DenseCode<F>) -> bool {
    let mut workspace = code.workspace().expect("membership workspace prepares");
    rows.iter().all(|row| {
        code.contains(row, &mut workspace)
            .expect("membership query")
    })
}

/// Subspace equality for dense codes: equal dimension, each side's span
/// contained in the other.
pub fn same_dense_subspace<F: FieldBuffer>(a: &DenseCode<F>, b: &DenseCode<F>) -> bool {
    if a.dimension() != b.dimension() || a.length() != b.length() {
        return false;
    }
    let rows_a = dense_rows(a);
    let rows_b = dense_rows(b);
    all_contained(&rows_a, b) && all_contained(&rows_b, a)
}

/// Rows of a binary code's materialized generator, as typed words.
fn binary_rows(code: &BinaryCode) -> Vec<Vec<Elem<linear_code::matrix::Gf2>>> {
    let generator = code.generator().expect("test generator materialization");
    (0..generator.rows())
        .map(|row| {
            (0..generator.cols())
                .map(|col| {
                    if generator.get(row, col) {
                        Elem::ONE
                    } else {
                        Elem::ZERO
                    }
                })
                .collect()
        })
        .collect()
}

/// Every word of `rows` lies in `code`.
fn binary_all_contained(rows: &[Vec<Elem<linear_code::matrix::Gf2>>], code: &BinaryCode) -> bool {
    let mut workspace = code.workspace().expect("membership workspace prepares");
    rows.iter().all(|row| {
        code.contains(row, &mut workspace)
            .expect("membership query")
    })
}

/// Subspace equality for bit-packed codes, under the same criterion.
pub fn same_binary_subspace(a: &BinaryCode, b: &BinaryCode) -> bool {
    if a.dimension() != b.dimension() || a.length() != b.length() {
        return false;
    }
    let rows_a = binary_rows(a);
    let rows_b = binary_rows(b);
    binary_all_contained(&rows_a, b) && binary_all_contained(&rows_b, a)
}

/// The inverse permutation of a validated bijection, for round-trip tests.
pub fn inverse_permutation(mapping: &[usize]) -> Vec<usize> {
    let mut inverse = vec![0; mapping.len()];
    for (new, &old) in mapping.iter().enumerate() {
        inverse[old] = new;
    }
    inverse
}
