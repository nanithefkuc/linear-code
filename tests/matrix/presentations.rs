//! Construction paths, ranks, endpoints, membership/syndrome agreement, and
//! cross-plan workspace reuse for [`DenseCode`].
//!
//! Every containment claim is checked against the bounded codeword oracle
//! (an algebraically independent systematic-encoding path) or against
//! hand-computed values; nothing asserts on source text or incidental basis
//! ordering.

use crate::common;
use crate::matrix_common;

use common::{ambient_words, enumerate_codewords, gf256_alphabet, prime_alphabet};
use fgf::{Elem, FiniteField};
use gfm::dense::Matrix;
use linear_code::code::{Code, Dimension, Membership, Syndrome};
use linear_code::error::CodeError;
use linear_code::matrix::DenseCode;
use matrix_common::same_dense_subspace;

type Gf2 = FiniteField<2, 1>;
type Gf5 = FiniteField<5, 1>;

/// Builds a dense matrix from typed rows (rectangular input asserted).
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

fn e2(value: u64) -> Elem<Gf2> {
    Elem::<Gf2>::from_residue(value).expect("residue below 2")
}

fn e5(value: u64) -> Elem<Gf5> {
    Elem::<Gf5>::from_residue(value).expect("residue below 5")
}

/// GF(5), independent rows, exact membership against the enumerated set and
/// the whole ambient space.
#[test]
fn independent_generator_agrees_with_enumeration() {
    let code = DenseCode::from_generator(matrix_from_elems(&[
        vec![e5(1), e5(2), e5(0)],
        vec![e5(0), e5(1), e5(2)],
    ]))
    .expect("valid spanning set");
    assert_eq!(code.length(), 3);
    assert_eq!(code.dimension(), 2);

    let alphabet = prime_alphabet::<5>();
    assert_eq!(alphabet.len(), 5);
    let plan = code
        .systematic(&code.default_information_set())
        .expect("the default information set is valid by construction");
    let codewords = enumerate_codewords(&plan, &alphabet);
    assert_eq!(codewords.len(), 25, "q^k codewords, injective encoding");

    // Exhaustive ambient agreement: membership decides exactly set inclusion.
    let mut workspace = code.workspace().expect("prepares");
    for word in ambient_words(&alphabet, 3) {
        let member = code.contains(&word, &mut workspace).expect("query");
        assert_eq!(member, codewords.contains(&word), "word {word:?}");
    }
}

/// Dependent generator rows: valid presentation, rank from the cached
/// decomposition, span unchanged.
#[test]
fn dependent_generator_rows_reduce_rank_without_changing_the_span() {
    let dependent = DenseCode::from_generator(matrix_from_elems(&[
        vec![e5(1), e5(2), e5(0)],
        vec![e5(2), e5(4), e5(0)],
    ]))
    .expect("dependent rows are a valid spanning set");
    assert_eq!(dependent.dimension(), 1);

    let single =
        DenseCode::from_generator(matrix_from_elems(&[vec![e5(1), e5(2), e5(0)]])).expect("ok");
    assert!(same_dense_subspace(&dependent, &single));

    let alphabet = prime_alphabet::<5>();
    let plan_a = dependent
        .systematic(&dependent.default_information_set())
        .expect("valid");
    let plan_b = single
        .systematic(&single.default_information_set())
        .expect("valid");
    assert_eq!(
        enumerate_codewords(&plan_a, &alphabet),
        enumerate_codewords(&plan_b, &alphabet)
    );
}

/// Redundant and zero check rows: stored count drives `check_count`, the
/// syndrome keeps the supplied check order, and the span matches the
/// equivalent generator presentation.
#[test]
fn redundant_checks_preserve_order_and_count() {
    let checks = matrix_from_elems(&[
        vec![e2(1), e2(1), e2(0)],
        vec![e2(0), e2(1), e2(1)],
        vec![e2(1), e2(0), e2(1)],
    ]);
    let code = DenseCode::from_parity_check(checks.clone()).expect("valid checks");
    assert_eq!(code.length(), 3);
    assert_eq!(code.dimension(), 1);
    assert_eq!(code.check_count(), 3, "stored rows, not n - k");

    let mut syndrome = vec![Elem::<Gf2>::ZERO; code.check_count()];
    code.syndrome_into(
        &[e2(1), e2(0), e2(0)],
        &mut syndrome,
        &mut code.workspace().expect("prepares"),
    )
    .expect("query");
    assert_eq!(syndrome, vec![e2(1), e2(0), e2(1)], "supplied check order");

    code.syndrome_into(
        &[e2(1), e2(1), e2(1)],
        &mut syndrome,
        &mut code.workspace().expect("prepares"),
    )
    .expect("query");
    assert_eq!(syndrome, vec![e2(0); 3]);

    // A redundant zero row joins without changing rank or dimension.
    let with_zero = matrix_from_elems(&[
        vec![e2(1), e2(1), e2(0)],
        vec![e2(0), e2(1), e2(1)],
        vec![e2(1), e2(0), e2(1)],
        vec![e2(0), e2(0), e2(0)],
    ]);
    let padded = DenseCode::from_parity_check(with_zero).expect("valid");
    assert_eq!(padded.dimension(), 1);
    assert_eq!(padded.check_count(), 4);
    assert!(same_dense_subspace(&code, &padded));

    // The span is the repetition line.
    let repetition =
        DenseCode::from_generator(matrix_from_elems(&[vec![e2(1), e2(1), e2(1)]])).expect("valid");
    assert!(same_dense_subspace(&code, &repetition));

    let mut workspace = code.workspace().expect("prepares");
    assert!(
        code.contains(&[e2(1), e2(1), e2(1)], &mut workspace)
            .expect("q")
    );
    assert!(
        !code
            .contains(&[e2(1), e2(0), e2(0)], &mut workspace)
            .expect("q")
    );
}

/// Pair validation: widths, first violating orthogonality entry, rank sum,
/// and one genuinely equivalent exact pair.
#[test]
fn pair_validation_covers_every_checked_condition() {
    // Width mismatch.
    let width_error = DenseCode::from_pair(
        matrix_from_elems(&[vec![e2(1), e2(0), e2(0)]]),
        matrix_from_elems(&[vec![e2(1), e2(0)]]),
    )
    .expect_err("widths differ");
    assert_eq!(
        width_error,
        CodeError::WidthMismatch {
            generator_cols: 3,
            check_cols: 2
        }
    );

    // Nonorthogonal pair, reported at the violating entry.
    let orthogonal_error = DenseCode::from_pair(
        matrix_from_elems(&[vec![e2(1), e2(1)]]),
        matrix_from_elems(&[vec![e2(1), e2(0)]]),
    )
    .expect_err("not orthogonal");
    assert_eq!(
        orthogonal_error,
        CodeError::NotOrthogonal { row: 0, col: 0 }
    );

    // Orthogonal but rank-incomplete: 1 + 1 ≠ 3.
    let rank_error = DenseCode::from_pair(
        matrix_from_elems(&[vec![e2(1), e2(0), e2(0)]]),
        matrix_from_elems(&[vec![e2(0), e2(1), e2(0)]]),
    )
    .expect_err("ranks do not sum to n");
    assert_eq!(
        rank_error,
        CodeError::RankSumMismatch {
            generator_rank: 1,
            check_rank: 1,
            length: 3
        }
    );

    // An exact pair: G spans {c0 = 0}, H is that single check.
    let paired = DenseCode::from_pair(
        matrix_from_elems(&[vec![e2(0), e2(1), e2(0)], vec![e2(0), e2(0), e2(1)]]),
        matrix_from_elems(&[vec![e2(1), e2(0), e2(0)]]),
    )
    .expect("exact pair");
    assert_eq!(paired.dimension(), 2);
    let reference = DenseCode::from_generator(matrix_from_elems(&[
        vec![e2(0), e2(1), e2(0)],
        vec![e2(0), e2(0), e2(1)],
    ]))
    .expect("valid");
    assert!(same_dense_subspace(&paired, &reference));
}

/// Endpoint states: zero at positive n and length zero, full space, and the
/// rank-collapse normalizations on both construction paths.
#[test]
fn endpoint_states_are_explicit_and_complete() {
    // Zero code from an all-zero (but positively shaped) generator.
    let zero =
        DenseCode::from_generator(Matrix::<Gf2>::zeros(2, 3).expect("geometry")).expect("valid");
    assert_eq!(zero.length(), 3);
    assert_eq!(zero.dimension(), 0);
    let mut workspace = zero.workspace().expect("prepares");
    assert!(
        zero.contains(&[e2(0), e2(0), e2(0)], &mut workspace)
            .expect("q")
    );
    assert!(
        !zero
            .contains(&[e2(0), e2(0), e2(1)], &mut workspace)
            .expect("q")
    );
    // The zero code's checks are the identity: syndrome = word.
    let mut syndrome = vec![e2(0); zero.check_count()];
    zero.syndrome_into(&[e2(1), e2(0), e2(0)], &mut syndrome, &mut workspace)
        .expect("query");
    assert_eq!(syndrome, vec![e2(1), e2(0), e2(0)]);

    // Full space from an empty check set.
    let full =
        DenseCode::from_parity_check(Matrix::<Gf2>::zeros(0, 3).expect("geometry")).expect("ok");
    assert_eq!(full.dimension(), 3);
    assert_eq!(full.check_count(), 0);
    assert!(
        full.contains(
            &[e2(1), e2(1), e2(1)],
            &mut full.workspace().expect("prepares")
        )
        .expect("q")
    );

    // Full-rank checks define the zero code while retaining their rows;
    // full-rank generators normalize to the full space.
    let collapsed =
        DenseCode::from_parity_check(Matrix::<Gf2>::identity(3).expect("geometry")).expect("valid");
    assert_eq!(collapsed.dimension(), 0);
    let expanded =
        DenseCode::from_generator(Matrix::<Gf2>::identity(3).expect("geometry")).expect("valid");
    assert_eq!(expanded.dimension(), 3);

    // Length zero on both paths.
    let zero_length_g =
        DenseCode::from_generator(Matrix::<Gf2>::zeros(1, 0).expect("geometry")).expect("ok");
    assert_eq!(zero_length_g.length(), 0);
    assert_eq!(zero_length_g.dimension(), 0);
    let zero_length_h =
        DenseCode::from_parity_check(Matrix::<Gf2>::zeros(1, 0).expect("geometry")).expect("ok");
    assert_eq!(zero_length_h.length(), 0);
    assert!(
        zero_length_g
            .contains(&[], &mut zero_length_g.workspace().expect("prepares"))
            .expect("q")
    );
}

/// The binary-extension axis: GF(2^8) under the AES polynomial exercises a
/// multibyte-lane field through the same dense path.
#[test]
fn wide_binary_extension_axis() {
    use common::Gf256;
    let alphabet = gf256_alphabet();
    assert_eq!(alphabet.len(), 256);

    // One-row span over GF(256): 256 codewords, well inside the caps.
    let code = DenseCode::from_generator(matrix_from_elems(&[vec![
        alphabet[3],
        alphabet[200],
        Elem::<Gf256>::ZERO,
    ]]))
    .expect("valid");
    assert_eq!(code.dimension(), 1);

    let plan = code
        .systematic(&code.default_information_set())
        .expect("valid");
    let codewords = enumerate_codewords(&plan, &alphabet);
    assert_eq!(codewords.len(), 256, "q^k over the extension field");

    // Deterministic structured samples agree with the enumerated set.
    let mut workspace = code.workspace().expect("prepares");
    for i in 0..16usize {
        let word = vec![
            alphabet[(i * 7) % 256],
            alphabet[(i * 41 + 3) % 256],
            alphabet[(i * 97 + 11) % 256],
        ];
        let member = code.contains(&word, &mut workspace).expect("query");
        assert_eq!(member, codewords.contains(&word), "sample {i}");
    }

    // Scaling one generator row by a nonzero field element preserves the span.
    let scaled = DenseCode::from_generator(matrix_from_elems(&[vec![
        alphabet[3].mul(alphabet[17]),
        alphabet[200].mul(alphabet[17]),
        Elem::<Gf256>::ZERO,
    ]]))
    .expect("valid");
    assert!(same_dense_subspace(&code, &scaled));
}

/// Cross-plan workspace reuse (W1 gate): one workspace object serves
/// distinct same-geometry generator plans; stale plan-bound cache data must
/// never leak between plans, in either direction, across capabilities.
#[test]
fn workspaces_reuse_across_distinct_same_geometry_plans() {
    let spans = [[1u64, 1, 0], [1, 0, 1], [0, 1, 1]];
    let codes: Vec<DenseCode<Gf2>> = spans
        .iter()
        .map(|span| {
            DenseCode::from_generator(matrix_from_elems(&[vec![
                e2(span[0]),
                e2(span[1]),
                e2(span[2]),
            ]]))
            .expect("valid")
        })
        .collect();

    // Fresh-workspace oracle answers for a fixed corpus.
    let corpus = [
        [0, 0, 0],
        [1, 1, 0],
        [1, 0, 1],
        [0, 1, 1],
        [1, 1, 1],
        [1, 0, 0],
    ];
    let oracle: Vec<Vec<bool>> = codes
        .iter()
        .map(|code| {
            let mut fresh = code.workspace().expect("prepares");
            corpus
                .iter()
                .map(|word| {
                    code.contains(&[e2(word[0]), e2(word[1]), e2(word[2])], &mut fresh)
                        .expect("query")
                })
                .collect()
        })
        .collect();

    // Ping-pong the shared workspace across plans in every order: each
    // step must rebind transparently when the plan differs.
    let mut shared = codes[0].workspace().expect("prepares");
    for second in [1, 2, 0, 2, 1, 0] {
        for (position, word) in corpus.iter().enumerate() {
            let got = codes[second]
                .contains(&[e2(word[0]), e2(word[1]), e2(word[2])], &mut shared)
                .expect("query through a rebound workspace");
            assert_eq!(
                got, oracle[second][position],
                "plan {second} word {position}"
            );
        }
    }

    // Syndromes share the same rebound-state machinery: generator-presented
    // plans derive their checks inside the workspace.
    let code = &codes[0];
    let mut syndrome_shared = code.workspace().expect("prepares");
    let mut out = vec![Elem::<Gf2>::ZERO; code.check_count()];
    code.syndrome_into(&[e2(1), e2(1), e2(0)], &mut out, &mut syndrome_shared)
        .expect("query");
    assert_eq!(out, vec![e2(0); out.len()], "a codeword has zero syndrome");
    // Rebind through another plan, then back: results stay correct.
    codes[1]
        .contains(&[e2(1), e2(0), e2(1)], &mut syndrome_shared)
        .expect("query");
    code.syndrome_into(&[e2(1), e2(1), e2(0)], &mut out, &mut syndrome_shared)
        .expect("query after rebind");
    assert_eq!(out, vec![e2(0); out.len()]);
}

/// Materialized generators and checks agree with the code they came from.
#[test]
fn materialization_shapes_and_semantics() {
    let code = DenseCode::from_generator(matrix_from_elems(&[
        vec![e5(1), e5(2), e5(0)],
        vec![e5(0), e5(1), e5(2)],
    ]))
    .expect("valid");

    // Generator-presented: the stored rows come back as supplied.
    let generator = code.generator().expect("materializes");
    assert_eq!(generator.rows(), 2);
    assert_eq!(generator.cols(), 3);
    assert_eq!(generator.get(0, 1), e5(2));

    // Check-presented derivation: an independent basis of the right count.
    let checks = code.parity_check().expect("materializes");
    assert_eq!(checks.rows(), 3 - code.dimension());
    let check_backed =
        DenseCode::from_parity_check(checks.clone()).expect("derived checks describe the code");
    assert!(same_dense_subspace(&code, &check_backed));

    // Every codeword has zero syndrome under the derived checks.
    let alphabet = prime_alphabet::<5>();
    let plan = code
        .systematic(&code.default_information_set())
        .expect("valid");
    let mut syndrome_workspace = code.workspace().expect("prepares");
    let mut syndrome = vec![Elem::<Gf5>::ZERO; code.check_count()];
    for word in enumerate_codewords(&plan, &alphabet) {
        code.syndrome_into(&word, &mut syndrome, &mut syndrome_workspace)
            .expect("query");
        assert!(syndrome.iter().all(|entry| entry.is_zero()));
    }
}

#[test]
fn endpoint_check_presentations_keep_row_count_order_and_redundancy() {
    let full = DenseCode::<Gf5>::from_parity_check(Matrix::zeros(3, 2).unwrap()).unwrap();
    assert_eq!(full.dimension(), 2);
    assert_eq!(full.check_count(), 3);
    let mut syndrome = vec![e5(4); 3];
    full.syndrome_into(
        &[e5(2), e5(3)],
        &mut syndrome,
        &mut full.workspace().unwrap(),
    )
    .unwrap();
    assert_eq!(syndrome, vec![e5(0); 3]);

    let checks = matrix_from_elems(&[vec![e5(1), e5(0)], vec![e5(0), e5(1)], vec![e5(1), e5(0)]]);
    let zero = DenseCode::from_parity_check(checks).unwrap();
    assert_eq!(zero.dimension(), 0);
    assert_eq!(zero.check_count(), 3);
    zero.syndrome_into(
        &[e5(2), e5(3)],
        &mut syndrome,
        &mut zero.workspace().unwrap(),
    )
    .unwrap();
    assert_eq!(syndrome, vec![e5(2), e5(3), e5(2)]);
    let (shortened, _) = zero.shorten(&[0]).unwrap();
    assert_eq!(shortened.dimension(), 0);
    assert_eq!(shortened.length(), 1);

    use linear_code::matrix::BinaryCode;
    let mut checks = gfm::bits::BitMatrix::zeros(3, 2).unwrap();
    checks.set(0, 0, true);
    checks.set(1, 1, true);
    checks.set(2, 0, true);
    let zero = BinaryCode::from_parity_check(checks).unwrap();
    assert_eq!(zero.dimension(), 0);
    assert_eq!(zero.check_count(), 3);
    let mut packed = [0u8];
    zero.syndrome_into_packed(&[1], &mut packed, &mut zero.workspace().unwrap())
        .unwrap();
    assert_eq!(packed[0] & 7, 5);
    let (shortened, _) = zero.shorten(&[0]).unwrap();
    assert_eq!(shortened.dimension(), 0);
    assert_eq!(shortened.length(), 1);
    let full = BinaryCode::from_parity_check(gfm::bits::BitMatrix::zeros(3, 2).unwrap()).unwrap();
    assert_eq!(full.check_count(), 3);
    full.syndrome_into_packed(&[3], &mut packed, &mut full.workspace().unwrap())
        .unwrap();
    assert_eq!(packed[0] & 7, 0);
}

#[test]
#[should_panic(expected = "incompatible geometry")]
fn workspace_rejects_a_different_dimension() {
    let zero = DenseCode::<Gf5>::from_generator(Matrix::zeros(0, 2).unwrap()).unwrap();
    let full = DenseCode::<Gf5>::from_generator(Matrix::identity(2).unwrap()).unwrap();
    let mut workspace = zero.workspace().unwrap();
    let _ = full.contains(&[e5(0), e5(0)], &mut workspace);
}

#[test]
fn zero_width_checks_preserve_the_supplied_equations() {
    use linear_code::matrix::BinaryCode;
    let dense = DenseCode::<Gf5>::from_parity_check(Matrix::zeros(3, 0).unwrap()).unwrap();
    let binary = BinaryCode::from_parity_check(gfm::bits::BitMatrix::zeros(3, 0).unwrap()).unwrap();
    let mut dense_ws = dense.workspace().unwrap();
    let mut binary_ws = binary.workspace().unwrap();
    assert_eq!(
        (dense.length(), dense.dimension(), dense.check_count()),
        (0, 0, 3)
    );
    assert_eq!(
        (binary.length(), binary.dimension(), binary.check_count()),
        (0, 0, 3)
    );
    assert!(dense.contains(&[], &mut dense_ws).unwrap());
    assert!(binary.contains(&[], &mut binary_ws).unwrap());
    let mut dense_out = [e5(1); 3];
    let mut binary_out = [Elem::<linear_code::matrix::Gf2>::ONE; 3];
    dense
        .syndrome_into(&[], &mut dense_out, &mut dense_ws)
        .unwrap();
    binary
        .syndrome_into(&[], &mut binary_out, &mut binary_ws)
        .unwrap();
    assert_eq!(dense_out, [e5(0); 3]);
    assert_eq!(binary_out, [Elem::<linear_code::matrix::Gf2>::ZERO; 3]);
    assert_eq!(dense.permute(&[]).0.check_count(), 3);
    assert_eq!(binary.permute(&[]).0.check_count(), 3);
    assert_eq!(dense.parity_check().unwrap().rows(), 3);
    assert_eq!(binary.parity_check().unwrap().rows(), 3);
}

#[test]
fn multicomponent_extension_systematic_and_check_paths_agree() {
    use fgf::FieldElem as _;
    use linear_code::code::Encoder;
    type F = fgf::extension::QuadMersenne31;
    let u = Elem::<F>::from_index(2_147_483_647).unwrap();
    let one = Elem::<F>::ONE;
    let zero = Elem::<F>::ZERO;
    let code = DenseCode::from_generator(matrix_from_elems(&[
        vec![one, zero, u, one],
        vec![zero, one, one, u],
    ]))
    .unwrap();
    let plan = code.systematic(&[2, 1]).unwrap();
    let mut enc_ws = plan.encoder_workspace().unwrap();
    let message = [u + one, u * u + u];
    let mut word = [zero; 4];
    plan.encode_into(&message, &mut word, &mut enc_ws).unwrap();
    assert_eq!([word[2], word[1]], message);
    let mut extracted = [zero; 2];
    plan.extract_into(&word, &mut extracted);
    assert_eq!(extracted, message);
    let checks = DenseCode::from_parity_check(code.parity_check().unwrap()).unwrap();
    let mut check_ws = checks.workspace().unwrap();
    assert!(checks.contains(&word, &mut check_ws).unwrap());
    let mut syndrome = [one; 2];
    checks
        .syndrome_into(&word, &mut syndrome, &mut check_ws)
        .unwrap();
    assert_eq!(syndrome, [zero; 2]);
    word[0] += one;
    assert!(!checks.contains(&word, &mut check_ws).unwrap());
}
