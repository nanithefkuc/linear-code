//! Generic code operations — dual, permutation, puncturing, shortening —
//! checked against independently enumerated codeword sets and hand-computed
//! expectations, including every endpoint outcome.

use crate::common;
use crate::matrix_common;

use common::{enumerate_codewords, prime_alphabet, shortened_words, transformed_words};
use fgf::{Elem, FiniteField};
use gfm::dense::Matrix;
use linear_code::code::{Code, Dimension, Membership};
use linear_code::matrix::DenseCode;
use linear_code::operations::CoordinateMap;
use matrix_common::{inverse_permutation, same_dense_subspace};

type Fp2 = FiniteField<2, 1>;
type Gf5 = FiniteField<5, 1>;

fn matrix_from_elems<F: fgf::FieldBuffer>(data: &[Vec<Elem<F>>]) -> Matrix<F> {
    let rows = data.len();
    let cols = data.first().map_or(0, Vec::len);
    let mut matrix = Matrix::zeros(rows, cols).expect("test geometry is representable");
    for (row, values) in data.iter().enumerate() {
        assert_eq!(values.len(), cols, "fixture rows must be rectangular");
        for (col, &value) in values.iter().enumerate() {
            matrix.set(row, col, value);
        }
    }
    matrix
}

fn e2(value: u64) -> Elem<Fp2> {
    Elem::<Fp2>::from_residue(value).expect("residue below 2")
}

fn e5(value: u64) -> Elem<Gf5> {
    Elem::<Gf5>::from_residue(value).expect("residue below 5")
}

/// Enumerates a code through its default systematic plan.
fn codewords_of<F: fgf::FieldBuffer>(
    code: &DenseCode<F>,
    alphabet: &[Elem<F>],
) -> Vec<Vec<Elem<F>>> {
    let plan = code
        .systematic(&code.default_information_set())
        .expect("default information set is valid by construction");
    enumerate_codewords(&plan, alphabet)
}

/// The workhorse fixture: GF(2), n = 4, G = [[1,1,0,0],[0,1,1,0]], whose
/// codewords are `(a, a+b, b, 0)`.
fn even_weight4() -> DenseCode<Fp2> {
    DenseCode::from_generator(matrix_from_elems(&[
        vec![e2(1), e2(1), e2(0), e2(0)],
        vec![e2(0), e2(1), e2(1), e2(0)],
    ]))
    .expect("valid")
}

/// Duality: dimension complementarity, the explicit dual basis, the
/// involutive law, the check-presentation shortcut, and the endpoint cycle.
#[test]
fn duality_complements_and_involutes() {
    let code = even_weight4();
    let dual = code.dual().expect("dual");
    assert_eq!(dual.length(), 4);
    assert_eq!(dual.dimension(), 4 - code.dimension());

    // The dual is {(y, y, y, d)}: orthogonal to both generator rows.
    let reference = DenseCode::from_generator(matrix_from_elems(&[
        vec![e2(1), e2(1), e2(1), e2(0)],
        vec![e2(0), e2(0), e2(0), e2(1)],
    ]))
    .expect("valid");
    assert!(same_dense_subspace(&dual, &reference));

    // Dual twice returns the original subspace.
    assert!(same_dense_subspace(
        &dual.dual().expect("dual again"),
        &code
    ));

    // A check-presented code's dual is the row space of H, redundancy
    // included: H = [[1,1,0],[0,1,1],[1,0,1]] spans the repetition line's
    // dual.
    let check_presented = DenseCode::from_parity_check(matrix_from_elems(&[
        vec![e2(1), e2(1), e2(0)],
        vec![e2(0), e2(1), e2(1)],
        vec![e2(1), e2(0), e2(1)],
    ]))
    .expect("valid");
    let check_dual = check_presented.dual().expect("dual");
    let h_rows = DenseCode::from_generator(matrix_from_elems(&[
        vec![e2(1), e2(1), e2(0)],
        vec![e2(0), e2(1), e2(1)],
        vec![e2(1), e2(0), e2(1)],
    ]))
    .expect("valid");
    assert!(same_dense_subspace(&check_dual, &h_rows));
    assert!(same_dense_subspace(
        &check_dual.dual().expect("dual"),
        &check_presented
    ));

    // Endpoint cycle: the full space dualizes to the zero code and back.
    let full = DenseCode::from_parity_check(Matrix::<Fp2>::zeros(0, 3).expect("g")).expect("valid");
    let zero = DenseCode::from_generator(Matrix::<Fp2>::zeros(1, 3).expect("g")).expect("valid");
    assert!(same_dense_subspace(&full.dual().expect("dual"), &zero));
    assert!(same_dense_subspace(&zero.dual().expect("dual"), &full));
}

/// Puncturing: caller-ordered keeps, set equality with the projection,
/// honest dimension drop, and the check-presentation path.
#[test]
fn puncturing_matches_the_projection() {
    let code = even_weight4();
    let alphabet = prime_alphabet::<2>();
    let parent = codewords_of(&code, &alphabet);

    // Dimension-preserving puncture: keep [0, 1].
    let (kept, map) = code.puncture(&[0, 1]).expect("puncture");
    assert_eq!(map.new_to_old(), &[0, 1]);
    assert_eq!(kept.length(), 2);
    assert_eq!(kept.dimension(), 2, "columns 0,1 of G are independent");
    assert_eq!(
        codewords_of(&kept, &alphabet),
        transformed_words(&map, &parent),
        "projection of the enumerated set"
    );

    // Dimension-dropping puncture: keep [0, 3]; column 3 of G vanishes.
    let (dropped, map) = code.puncture(&[0, 3]).expect("puncture");
    assert_eq!(dropped.dimension(), 1, "the dimension is never pinned to k");
    assert_ne!(dropped.dimension(), code.dimension());
    assert_eq!(map.new_to_old(), &[0, 3]);
    assert_eq!(
        codewords_of(&dropped, &alphabet),
        transformed_words(&map, &parent)
    );

    // Check-presented code: the basis is materialized, then punctured.
    let check_presented = DenseCode::from_parity_check(matrix_from_elems(&[
        vec![e2(1), e2(1), e2(0)],
        vec![e2(0), e2(1), e2(1)],
        vec![e2(1), e2(0), e2(1)],
    ]))
    .expect("valid");
    let (projected, map) = check_presented.puncture(&[0, 1]).expect("puncture");
    assert_eq!(projected.length(), 2);
    assert_eq!(
        codewords_of(&projected, &alphabet),
        transformed_words(&map, &codewords_of(&check_presented, &alphabet))
    );

    // Removing every coordinate lands on the length-zero state.
    let (empty, map) = code.puncture(&[]).expect("puncture to nothing");
    assert_eq!(empty.length(), 0);
    assert_eq!(empty.dimension(), 0);
    assert_eq!(map.new_to_old(), &[] as &[usize]);
    assert!(
        empty
            .contains(&[], &mut empty.workspace().expect("prepares"))
            .expect("query")
    );
}

/// Shortening: the constrained-message solve, set equality with the
/// independent constraint projection, difference from puncturing, and every
/// endpoint outcome.
#[test]
fn shortening_solves_the_surviving_message_subspace() {
    let code = even_weight4();
    let alphabet = prime_alphabet::<2>();
    let parent = codewords_of(&code, &alphabet);

    // Shorten at coordinate 0: surviving codewords have c0 = 0, then the
    // coordinate is removed. Expectation from the definition only.
    let (shortened, map) = code.shorten(&[0]).expect("shorten");
    assert_eq!(shortened.length(), 3);
    assert_eq!(shortened.dimension(), 1);
    assert_eq!(map.new_to_old(), &[1, 2, 3]);
    let expected = shortened_words(&[0], 4, &parent);
    assert_eq!(codewords_of(&shortened, &alphabet), expected);

    // Puncturing the same parent at the complement differs: it keeps all
    // four projected words at dimension 2.
    let (punctured, puncture_map) = code.puncture(&[1, 2, 3]).expect("puncture");
    assert_eq!(punctured.dimension(), 2);
    assert_eq!(
        codewords_of(&punctured, &alphabet),
        transformed_words(&puncture_map, &parent)
    );
    assert_ne!(
        codewords_of(&shortened, &alphabet),
        codewords_of(&punctured, &alphabet),
        "shortening is not puncturing"
    );

    // Shortening at k independent coordinates collapses to the zero code.
    let odd = DenseCode::from_generator(matrix_from_elems(&[
        vec![e5(1), e5(0), e5(1)],
        vec![e5(0), e5(1), e5(1)],
    ]))
    .expect("valid");
    let (collapsed, map) = odd.shorten(&[0, 1]).expect("shorten");
    assert_eq!(collapsed.length(), 1);
    assert_eq!(
        collapsed.dimension(),
        0,
        "two independent constraints on k=2"
    );
    assert_eq!(map.new_to_old(), &[2]);
    let mut workspace = collapsed.workspace().expect("prepares");
    assert!(collapsed.contains(&[e5(0)], &mut workspace).expect("q"));
    assert!(!collapsed.contains(&[e5(1)], &mut workspace).expect("q"));

    // Removing all coordinates yields length zero.
    let (empty, _) = code.shorten(&[0, 1, 2, 3]).expect("shorten everything");
    assert_eq!(empty.length(), 0);
    assert_eq!(empty.dimension(), 0);

    // A full space shortens to a full space of the new length.
    let full = DenseCode::from_parity_check(Matrix::<Fp2>::zeros(0, 3).expect("g")).expect("valid");
    let (shortened_full, _) = full.shorten(&[0]).expect("shorten");
    assert_eq!(shortened_full.length(), 2);
    assert_eq!(shortened_full.dimension(), 2, "the endpoint state is kept");

    // Shortening a check-presented code: only the all-zero word survives
    // the constraint on the repetition line, giving the zero endpoint.
    let check_presented = DenseCode::from_parity_check(matrix_from_elems(&[
        vec![e2(1), e2(1), e2(0)],
        vec![e2(0), e2(1), e2(1)],
        vec![e2(1), e2(0), e2(1)],
    ]))
    .expect("valid");
    let (zero, _) = check_presented.shorten(&[0]).expect("shorten");
    assert_eq!(zero.length(), 2);
    assert_eq!(zero.dimension(), 0);
    assert_eq!(
        codewords_of(&zero, &alphabet),
        shortened_words(&[0], 3, &codewords_of(&check_presented, &alphabet))
    );

    // An empty removal list is the identity on the code.
    let (same, map) = code.shorten(&[]).expect("no-op shorten");
    assert!(same_dense_subspace(&same, &code));
    assert_eq!(map.new_to_old(), &[0, 1, 2, 3]);
}

/// Permutation: word-set agreement under the reported map, inverse-bijection
/// round trip, endpoint stability, and structural misuse.
#[test]
fn permutation_round_trips_and_reports_coordinates() {
    let code = even_weight4();
    let alphabet = prime_alphabet::<2>();
    let parent = codewords_of(&code, &alphabet);

    let mapping = [2, 0, 3, 1];
    let (permuted, map) = code.permute(&mapping);
    assert_eq!(map.new_to_old(), &mapping);
    assert_eq!(permuted.dimension(), code.dimension());
    assert_eq!(
        codewords_of(&permuted, &alphabet),
        transformed_words(&CoordinateMap::new(4, mapping.to_vec()), &parent),
        "the permuted code enumerates the mapped words"
    );

    let (restored, _) = permuted.permute(&inverse_permutation(&mapping));
    assert!(same_dense_subspace(&restored, &code));

    // Endpoints are stable under permutation.
    let zero = DenseCode::from_generator(Matrix::<Fp2>::zeros(1, 3).expect("g")).expect("valid");
    let (permuted_zero, zero_map) = zero.permute(&[2, 1, 0]);
    assert_eq!(permuted_zero.dimension(), 0);
    assert_eq!(zero_map.new_to_old(), &[2, 1, 0]);

    let full = DenseCode::from_parity_check(Matrix::<Fp2>::zeros(0, 3).expect("g")).expect("valid");
    let (permuted_full, _) = full.permute(&[2, 1, 0]);
    assert_eq!(permuted_full.dimension(), 3);
}

#[test]
#[should_panic(expected = "repeated coordinate")]
fn puncturing_repeated_coordinates_panics() {
    let code = even_weight4();
    let _ = code.puncture(&[1, 1]);
}

#[test]
#[should_panic(expected = "out of range")]
fn puncturing_out_of_range_coordinates_panics() {
    let code = even_weight4();
    let _ = code.puncture(&[4]);
}

#[test]
#[should_panic(expected = "repeated coordinate")]
fn shortening_repeated_coordinates_panics() {
    let code = even_weight4();
    let _ = code.shorten(&[2, 2]);
}

#[test]
#[should_panic(expected = "bijection")]
fn permuting_a_non_bijective_mapping_panics() {
    let code = even_weight4();
    let _ = code.permute(&[0, 1, 2]);
}
