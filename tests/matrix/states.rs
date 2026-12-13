//! Every presentation state of [`DenseCode`] and [`BinaryCode`] — generator,
//! check, and pair presentations that normalize to the zero code, the full
//! space, a proper subspace, or length zero — audited against the bounded
//! codeword oracle through every query and coordinate operation.
//!
//! Each fixture is checked end to end: typed and packed membership and
//! syndromes over the whole ambient space, materialized generator and check
//! matrices, systematic encoding on both seams, the dual, puncturing,
//! shortening, and permutation. Expected sets are recomputed from the
//! enumerated codewords, never from the path under test.

use crate::common;

use common::{
    ambient_words, assert_panics, enumerate_codewords, prime_alphabet, shortened_words,
    transformed_words,
};
use fgf::{Elem, FieldBuffer, FiniteField, ops};
use gfm::bits::BitMatrix;
use gfm::dense::Matrix;
use linear_code::code::{Code, Dimension, Encoder, Membership, Syndrome};
use linear_code::error::CodeError;
use linear_code::matrix::{BinaryCode, DenseCode, Gf2, packed_to_word, word_to_packed};

type Gf5 = FiniteField<5, 1>;

fn e5(value: u64) -> Elem<Gf5> {
    Elem::<Gf5>::from_residue(value).expect("residue below 5")
}

fn dense(rows: usize, cols: usize, data: &[u64]) -> Matrix<Gf5> {
    assert_eq!(data.len(), rows * cols, "fixture shape");
    let mut matrix = Matrix::zeros(rows, cols).expect("test geometry is representable");
    for (index, &value) in data.iter().enumerate() {
        matrix.set(index / cols, index % cols, e5(value));
    }
    matrix
}

fn bits(rows: usize, cols: usize, data: &[u8]) -> BitMatrix {
    assert_eq!(data.len(), rows * cols, "fixture shape");
    let mut matrix = BitMatrix::zeros(rows, cols).expect("test geometry is representable");
    for (index, &value) in data.iter().enumerate() {
        matrix.set(index / cols, index % cols, value == 1);
    }
    matrix
}

fn binary_alphabet() -> Vec<Elem<Gf2>> {
    vec![Elem::<Gf2>::ZERO, Elem::<Gf2>::ONE]
}

fn dense_words<F: FieldBuffer>(code: &DenseCode<F>, alphabet: &[Elem<F>]) -> Vec<Vec<Elem<F>>> {
    let plan = code
        .systematic(&code.default_information_set())
        .expect("default information set is valid");
    enumerate_codewords(&plan, alphabet)
}

fn binary_words(code: &BinaryCode) -> Vec<Vec<Elem<Gf2>>> {
    let plan = code
        .systematic(&code.default_information_set())
        .expect("default information set is valid");
    enumerate_codewords(&plan, &binary_alphabet())
}

fn matrix_rows<F: FieldBuffer>(matrix: &Matrix<F>) -> Vec<Vec<Elem<F>>> {
    (0..matrix.rows())
        .map(|row| (0..matrix.cols()).map(|col| matrix.get(row, col)).collect())
        .collect()
}

fn bit_rows(matrix: &BitMatrix) -> Vec<Vec<Elem<Gf2>>> {
    (0..matrix.rows())
        .map(|row| {
            (0..matrix.cols())
                .map(|col| {
                    if matrix.get(row, col) {
                        Elem::<Gf2>::ONE
                    } else {
                        Elem::<Gf2>::ZERO
                    }
                })
                .collect()
        })
        .collect()
}

fn pow(base: usize, exponent: usize) -> usize {
    (0..exponent).fold(1, |acc, _| acc * base)
}

/// Coordinate selections exercised on every fixture of length `n`.
fn selections(n: usize) -> Vec<Vec<usize>> {
    let mut out = vec![Vec::new(), (0..n).rev().collect()];
    if n >= 3 {
        out.push(vec![2, 0]);
        out.push(vec![1]);
    }
    out
}

/// Audits one dense code: `kind` is the expected normalized state.
fn audit_dense(code: &DenseCode<Gf5>, kind: &str, length: usize, dimension: usize) {
    let alphabet = prime_alphabet::<5>();
    assert_eq!(code.length(), length);
    assert_eq!(code.dimension(), dimension);
    let debug = format!("{code:?}");
    assert!(debug.contains(&format!("kind: \"{kind}\"")), "{debug}");
    assert!(debug.contains(&format!("length: {length}")), "{debug}");

    let codewords = dense_words(code, &alphabet);
    assert_eq!(codewords.len(), pow(5, dimension));

    // Clones answer identically to the original.
    let copy = code.clone();
    assert_eq!(dense_words(&copy, &alphabet), codewords);

    // Typed and packed membership and syndromes over the ambient space.
    let mut membership = Membership::membership_workspace(code).expect("prepares");
    let mut syndromes = Syndrome::syndrome_workspace(code).expect("prepares");
    let checks = code.check_count();
    let mut syndrome = vec![Elem::<Gf5>::ZERO; checks];
    let mut packed_word = vec![0u8; length * Gf5::BYTES];
    let mut packed_syndrome = vec![0u8; checks * Gf5::BYTES];
    let mut expected_packed = vec![0u8; checks * Gf5::BYTES];
    for word in ambient_words(&alphabet, length) {
        let member = codewords.binary_search(&word).is_ok();
        assert_eq!(
            code.contains(&word, &mut membership).expect("query"),
            member
        );
        ops::pack::<Gf5>(&mut packed_word, &word);
        assert_eq!(
            code.contains_packed(&packed_word, &mut membership)
                .expect("query"),
            member
        );
        code.syndrome_into(&word, &mut syndrome, &mut syndromes)
            .expect("query");
        assert_eq!(syndrome.iter().all(|s| s.is_zero()), member, "{word:?}");
        code.syndrome_into_packed(&packed_word, &mut packed_syndrome, &mut syndromes)
            .expect("query");
        ops::pack::<Gf5>(&mut expected_packed, &syndrome);
        assert_eq!(packed_syndrome, expected_packed);
    }

    // Materialized presentations describe the same subspace.
    let generator = code.generator().expect("materializes");
    assert_eq!(generator.cols(), length);
    for row in matrix_rows(&generator) {
        assert!(codewords.binary_search(&row).is_ok());
    }
    let parity = code.parity_check().expect("materializes");
    assert_eq!(parity.cols(), length);
    assert_eq!(parity.rows(), checks);
    if length > 0 {
        let from_checks = DenseCode::from_parity_check(parity).expect("valid checks");
        assert_eq!(dense_words(&from_checks, &alphabet), codewords);
        let from_generator = DenseCode::from_generator(generator).expect("valid rows");
        assert_eq!(dense_words(&from_generator, &alphabet), codewords);
    }

    // Systematic encoding: typed, element-to-packed, and fully packed seams
    // agree, and extraction recovers the message.
    let info = code.default_information_set();
    let plan = code.systematic(&info).expect("valid");
    let cloned_plan = plan.clone();
    assert!(format!("{plan:?}").contains("information"));
    assert_eq!(cloned_plan.information_set(), info.as_slice());
    let mut workspace = plan.encoder_workspace().expect("prepares");
    assert!(format!("{workspace:?}").contains("geometry"));
    let mut typed = vec![Elem::<Gf5>::ZERO; length];
    let mut packed = vec![0u8; length * Gf5::BYTES];
    let mut fully_packed = vec![0u8; length * Gf5::BYTES];
    let mut expected = vec![0u8; length * Gf5::BYTES];
    let mut recovered = vec![Elem::<Gf5>::ZERO; dimension];
    let message: Vec<Elem<Gf5>> = (0..dimension).map(|i| e5(i as u64 % 4 + 1)).collect();
    let mut packed_message = vec![0u8; dimension * Gf5::BYTES];
    ops::pack::<Gf5>(&mut packed_message, &message);
    cloned_plan
        .encode_into(&message, &mut typed, &mut workspace)
        .expect("encodes");
    assert!(codewords.binary_search(&typed).is_ok());
    ops::pack::<Gf5>(&mut expected, &typed);
    plan.encode_into_packed(&message, &mut packed);
    plan.encode_packed_into(&packed_message, &mut fully_packed);
    assert_eq!(packed, expected);
    assert_eq!(fully_packed, expected);
    plan.extract_into(&typed, &mut recovered);
    assert_eq!(recovered, message);

    // The dual has the complementary dimension and returns the code.
    let dual = code.dual().expect("dual");
    assert_eq!(dual.length(), length);
    assert_eq!(dual.dimension(), length - dimension);
    let back = dual.dual().expect("dual again");
    assert_eq!(dense_words(&back, &alphabet), codewords);

    // Coordinate operations agree with the definitions on the codeword set.
    for keep in selections(length) {
        let (punctured, map) = code.puncture(&keep).expect("puncture");
        assert_eq!(
            dense_words(&punctured, &alphabet),
            transformed_words(&map, &codewords)
        );
        let (shortened, map) = code.shorten(&keep).expect("shorten");
        assert_eq!(
            dense_words(&shortened, &alphabet),
            shortened_words(&keep, map.old_length(), &codewords)
        );
    }
    let reversed: Vec<usize> = (0..length).rev().collect();
    let (permuted, map) = code.permute(&reversed);
    assert_eq!(
        dense_words(&permuted, &alphabet),
        transformed_words(&map, &codewords)
    );

    // One workspace serves both presentations of the same geometry and
    // rebinds rather than answering with stale checks.
    let probe: Vec<Elem<Gf5>> = (0..length).map(|i| e5(i as u64 % 5)).collect();
    let mut reversed_probe = probe.clone();
    reversed_probe.reverse();
    let mut shared = code.workspace().expect("prepares");
    let in_code = code.contains(&probe, &mut shared).expect("query");
    let in_permuted = permuted.contains(&reversed_probe, &mut shared).expect("q");
    assert_eq!(in_code, in_permuted);
    assert_eq!(in_code, codewords.binary_search(&probe).is_ok());
    assert!(format!("{shared:?}").contains("DenseWorkspace"));
}

/// Audits one binary code against its expected geometry.
fn audit_binary(code: &BinaryCode, length: usize, dimension: usize) {
    assert_eq!(code.length(), length);
    assert_eq!(code.dimension(), dimension);
    let codewords = binary_words(code);
    assert_eq!(codewords.len(), pow(2, dimension));
    assert_eq!(binary_words(&code.clone()), codewords);

    let mut membership = Membership::membership_workspace(code).expect("prepares");
    let mut syndromes = Syndrome::syndrome_workspace(code).expect("prepares");
    let checks = code.check_count();
    let mut syndrome = vec![Elem::<Gf2>::ZERO; checks];
    let mut packed_syndrome = vec![0u8; ops::bits::bytes_for(checks)];
    for word in ambient_words(&binary_alphabet(), length) {
        let member = codewords.binary_search(&word).is_ok();
        assert_eq!(
            code.contains(&word, &mut membership).expect("query"),
            member
        );
        let packed_word = word_to_packed(&word);
        assert_eq!(
            code.contains_packed(&packed_word, &mut membership)
                .expect("query"),
            member
        );
        code.syndrome_into(&word, &mut syndrome, &mut syndromes)
            .expect("query");
        assert_eq!(syndrome.iter().all(|s| s.is_zero()), member, "{word:?}");
        code.syndrome_into_packed(&packed_word, &mut packed_syndrome, &mut syndromes)
            .expect("query");
        assert_eq!(packed_to_word(&packed_syndrome, checks), syndrome);
    }

    let generator = code.generator().expect("materializes");
    assert_eq!(generator.cols(), length);
    for row in bit_rows(&generator) {
        assert!(codewords.binary_search(&row).is_ok());
    }
    let parity = code.parity_check().expect("materializes");
    assert_eq!(parity.rows(), checks);
    if length > 0 {
        let from_checks = BinaryCode::from_parity_check(parity).expect("valid checks");
        assert_eq!(binary_words(&from_checks), codewords);
        let from_generator = BinaryCode::from_generator(generator).expect("valid rows");
        assert_eq!(binary_words(&from_generator), codewords);
    }

    let info = code.default_information_set();
    let plan = code.systematic(&info).expect("valid");
    let mut workspace = plan.encoder_workspace().expect("prepares");
    let message: Vec<Elem<Gf2>> = (0..dimension)
        .map(|i| {
            if i % 3 == 1 {
                Elem::<Gf2>::ZERO
            } else {
                Elem::<Gf2>::ONE
            }
        })
        .collect();
    let mut typed = vec![Elem::<Gf2>::ONE; length];
    plan.encode_into(&message, &mut typed, &mut workspace)
        .expect("encodes");
    assert!(codewords.binary_search(&typed).is_ok());
    let mut packed = vec![0xFFu8; ops::bits::bytes_for(length)];
    plan.encode_into_packed(&word_to_packed(&message), &mut packed);
    assert_eq!(packed_to_word(&packed, length), typed);
    let mut recovered = vec![Elem::<Gf2>::ZERO; dimension];
    plan.extract_into(&typed, &mut recovered);
    assert_eq!(recovered, message);

    let dual = code.dual().expect("dual");
    assert_eq!(dual.dimension(), length - dimension);
    assert_eq!(binary_words(&dual.dual().expect("dual again")), codewords);

    for keep in selections(length) {
        let (punctured, map) = code.puncture(&keep).expect("puncture");
        assert_eq!(
            binary_words(&punctured),
            transformed_words(&map, &codewords)
        );
        let (shortened, map) = code.shorten(&keep).expect("shorten");
        assert_eq!(
            binary_words(&shortened),
            shortened_words(&keep, map.old_length(), &codewords)
        );
    }
    let reversed: Vec<usize> = (0..length).rev().collect();
    let (permuted, map) = code.permute(&reversed);
    assert_eq!(binary_words(&permuted), transformed_words(&map, &codewords));
}

// GF(5), n = 4: G spans a [4, 2] code whose checks are H.
const G2: [u64; 8] = [1, 0, 1, 2, 0, 1, 3, 4];
const H2: [u64; 8] = [4, 2, 1, 0, 3, 1, 0, 1];

#[test]
fn dense_generator_presentations_cover_every_state() {
    let zero_rows = DenseCode::from_generator(dense(0, 4, &[])).expect("valid");
    audit_dense(&zero_rows, "zero", 4, 0);
    let zero_entries = DenseCode::from_generator(dense(2, 4, &[0; 8])).expect("valid");
    audit_dense(&zero_entries, "zero", 4, 0);
    let identity = DenseCode::from_generator(dense(
        4,
        4,
        &[1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    ))
    .expect("valid");
    audit_dense(&identity, "full", 4, 4);
    let proper = DenseCode::from_generator(dense(2, 4, &G2)).expect("valid");
    audit_dense(&proper, "generator", 4, 2);
    let mut dependent = G2.to_vec();
    dependent.extend([1, 1, 4, 1]);
    let dependent = DenseCode::from_generator(dense(3, 4, &dependent)).expect("valid");
    audit_dense(&dependent, "generator", 4, 2);
    assert!(format!("{dependent:?}").contains("generator_rows: 3"));
    let empty = DenseCode::from_generator(dense(2, 0, &[])).expect("valid");
    audit_dense(&empty, "zero", 0, 0);
}

#[test]
fn dense_check_presentations_cover_every_state() {
    let no_checks = DenseCode::from_parity_check(dense(0, 4, &[])).expect("valid");
    audit_dense(&no_checks, "full", 4, 4);
    let zero_checks = DenseCode::from_parity_check(dense(2, 4, &[0; 8])).expect("valid");
    audit_dense(&zero_checks, "check", 4, 4);
    let all_checks = DenseCode::from_parity_check(dense(
        4,
        4,
        &[1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    ))
    .expect("valid");
    audit_dense(&all_checks, "check", 4, 0);
    let proper = DenseCode::from_parity_check(dense(2, 4, &H2)).expect("valid");
    audit_dense(&proper, "check", 4, 2);
    let mut redundant = H2.to_vec();
    redundant.extend([2, 3, 1, 1]);
    let redundant = DenseCode::from_parity_check(dense(3, 4, &redundant)).expect("valid");
    audit_dense(&redundant, "check", 4, 2);
    assert_eq!(redundant.check_count(), 3, "supplied redundancy is kept");
    assert!(format!("{redundant:?}").contains("check_rows: 3"));
    let empty = DenseCode::from_parity_check(dense(3, 0, &[])).expect("valid");
    audit_dense(&empty, "check", 0, 0);
}

#[test]
fn dense_pairs_normalize_to_their_state() {
    let identity = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
    let zero = DenseCode::from_pair(dense(0, 4, &[]), dense(4, 4, &identity)).expect("valid");
    audit_dense(&zero, "zero", 4, 0);
    let full = DenseCode::from_pair(dense(4, 4, &identity), dense(0, 4, &[])).expect("valid");
    audit_dense(&full, "full", 4, 4);
    let proper = DenseCode::from_pair(dense(2, 4, &G2), dense(2, 4, &H2)).expect("valid");
    audit_dense(&proper, "generator", 4, 2);
    let empty = DenseCode::from_pair(dense(0, 0, &[]), dense(0, 0, &[])).expect("valid");
    audit_dense(&empty, "zero", 0, 0);
    assert_eq!(
        DenseCode::from_pair(dense(2, 4, &G2), dense(0, 4, &[])).err(),
        Some(CodeError::RankSumMismatch {
            generator_rank: 2,
            check_rank: 0,
            length: 4,
        })
    );
}

// GF(2), n = 5: G spans a [5, 2] code whose checks are H.
const BG: [u8; 10] = [1, 0, 1, 1, 0, 0, 1, 1, 0, 1];
const BH: [u8; 15] = [1, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1];
const BI: [u8; 25] = [
    1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1,
];

#[test]
fn binary_presentations_cover_every_state() {
    let cases = [
        (BinaryCode::from_generator(bits(0, 5, &[])), 5, 0),
        (BinaryCode::from_generator(bits(2, 5, &[0; 10])), 5, 0),
        (BinaryCode::from_generator(bits(5, 5, &BI)), 5, 5),
        (BinaryCode::from_generator(bits(2, 5, &BG)), 5, 2),
        // Dependent rows: the third row is the sum of the first two.
        (
            BinaryCode::from_generator(bits(3, 5, &[1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1])),
            5,
            2,
        ),
        (BinaryCode::from_generator(bits(0, 0, &[])), 0, 0),
        (BinaryCode::from_parity_check(bits(0, 5, &[])), 5, 5),
        (BinaryCode::from_parity_check(bits(2, 5, &[0; 10])), 5, 5),
        (BinaryCode::from_parity_check(bits(5, 5, &BI)), 5, 0),
        (BinaryCode::from_parity_check(bits(3, 5, &BH)), 5, 2),
        (BinaryCode::from_parity_check(bits(2, 0, &[])), 0, 0),
        (
            BinaryCode::from_pair(bits(0, 5, &[]), bits(5, 5, &BI)),
            5,
            0,
        ),
        (
            BinaryCode::from_pair(bits(5, 5, &BI), bits(0, 5, &[])),
            5,
            5,
        ),
        (
            BinaryCode::from_pair(bits(2, 5, &BG), bits(3, 5, &BH)),
            5,
            2,
        ),
        (
            BinaryCode::from_pair(bits(0, 0, &[]), bits(0, 0, &[])),
            0,
            0,
        ),
    ];
    for (code, length, dimension) in cases {
        let code = code.expect("valid presentation");
        audit_binary(&code, length, dimension);
    }
    let mut redundant = BH.to_vec();
    redundant.extend([0, 1, 1, 1, 0]);
    let redundant = BinaryCode::from_parity_check(bits(4, 5, &redundant)).expect("valid");
    assert_eq!(redundant.check_count(), 4, "supplied redundancy is kept");
    audit_binary(&redundant, 5, 2);
    assert_eq!(
        BinaryCode::from_pair(bits(2, 5, &BG), bits(0, 5, &[])).err(),
        Some(CodeError::RankSumMismatch {
            generator_rank: 2,
            check_rank: 0,
            length: 5,
        })
    );
}

/// Over 256 message symbols the fully packed encoder leaves its fixed
/// stack decode buffer; the codeword must still match the typed seam.
#[test]
fn dense_wide_message_encodes_identically_on_every_seam() {
    let (k, n) = (260, 263);
    let mut generator = Matrix::<Gf5>::zeros(k, n).expect("representable");
    for row in 0..k {
        generator.set(row, row, e5(1));
        for col in k..n {
            generator.set(row, col, e5(((row * 3 + col) % 4 + 1) as u64));
        }
    }
    let code = DenseCode::from_generator(generator).expect("valid");
    let plan = code
        .systematic(&code.default_information_set())
        .expect("valid");
    let message: Vec<Elem<Gf5>> = (0..k).map(|i| e5((i % 5) as u64)).collect();
    let mut workspace = plan.encoder_workspace().expect("prepares");
    let mut typed = vec![Elem::<Gf5>::ZERO; n];
    plan.encode_into(&message, &mut typed, &mut workspace)
        .expect("encodes");
    let mut expected = vec![0u8; n * Gf5::BYTES];
    ops::pack::<Gf5>(&mut expected, &typed);
    let mut packed_message = vec![0u8; k * Gf5::BYTES];
    ops::pack::<Gf5>(&mut packed_message, &message);
    let mut packed = vec![0u8; n * Gf5::BYTES];
    plan.encode_packed_into(&packed_message, &mut packed);
    assert_eq!(packed, expected);
    let mut syndrome_ws = code.workspace().expect("prepares");
    assert!(code.contains(&typed, &mut syndrome_ws).expect("query"));
}

/// A scattered information set whose parity block exceeds the encoder's
/// stack staging buffer falls back to row accumulation; the result is still
/// the systematic codeword.
#[test]
fn dense_scattered_wide_parity_encodes_systematically() {
    let n = 4200;
    let mut generator = Matrix::<Gf5>::zeros(2, n).expect("representable");
    for col in 0..n {
        generator.set(0, col, e5((col % 5) as u64));
        generator.set(1, col, e5(((col * 2 + 1) % 5) as u64));
    }
    let code = DenseCode::from_generator(generator).expect("valid");
    assert_eq!(code.dimension(), 2);
    // Columns 3 and 1 restrict to [[3, 1], [2, 3]], which is invertible.
    let info = [3, 1];
    let plan = code.systematic(&info).expect("information set");
    let message = [e5(4), e5(2)];
    let mut packed = vec![0u8; n * Gf5::BYTES];
    plan.encode_into_packed(&message, &mut packed);
    let mut word = vec![Elem::<Gf5>::ZERO; n];
    ops::unpack::<Gf5>(&mut word, &packed);
    assert_eq!(word[3], message[0]);
    assert_eq!(word[1], message[1]);
    let mut workspace = plan.encoder_workspace().expect("prepares");
    let mut typed = vec![Elem::<Gf5>::ZERO; n];
    plan.encode_into(&message, &mut typed, &mut workspace)
        .expect("encodes");
    assert_eq!(word, typed);
    let mut membership = code.workspace().expect("prepares");
    assert!(code.contains(&word, &mut membership).expect("query"));
}

/// Errors render the values a caller needs to report them.
#[test]
fn error_messages_name_their_operands() {
    let cases = [
        (
            CodeError::WidthMismatch {
                generator_cols: 4,
                check_cols: 5,
            },
            "disagree on width: 4 vs 5 columns",
        ),
        (
            CodeError::NotOrthogonal { row: 1, col: 2 },
            "generator row 1 is not orthogonal to check row 2",
        ),
        (
            CodeError::RankSumMismatch {
                generator_rank: 2,
                check_rank: 1,
                length: 4,
            },
            "ranks 2 + 1 do not sum to the length 4",
        ),
        (
            CodeError::Capacity { rows: 7, cols: 9 },
            "matrix geometry (7, 9) exceeds the representable capacity",
        ),
        (
            CodeError::NotInformationSet,
            "not an information set: the restricted generator is singular",
        ),
    ];
    for (error, needle) in cases {
        let message = error.to_string();
        assert!(message.contains(needle), "{message}");
        let source: &dyn core::error::Error = &error;
        assert_eq!(source.to_string(), message);
    }
}

/// A lower-layer capacity refusal surfaces as plain shape data.
#[test]
fn capacity_refusal_carries_the_rejected_shape() {
    let refused = BitMatrix::zeros(usize::MAX, usize::MAX).expect_err("unrepresentable");
    assert_eq!(
        CodeError::from(refused),
        CodeError::Capacity {
            rows: usize::MAX,
            cols: usize::MAX,
        }
    );
}

/// The `[4, 2]` GF(5) code spanned by `(1,0,1,2)` and `(0,1,3,4)`.
fn dense_code() -> DenseCode<Gf5> {
    let data = [1, 0, 1, 2, 0, 1, 3, 4];
    let mut generator = Matrix::<Gf5>::zeros(2, 4).expect("representable");
    for (index, &value) in data.iter().enumerate() {
        generator.set(index / 4, index % 4, e5(value));
    }
    DenseCode::from_generator(generator).expect("valid")
}

/// Every wrong-length buffer, message, or information set panics naming the
/// operation and the offending and expected sizes (the `A3` classification).
#[test]
fn dense_code_rejects_wrong_lengths() {
    let code = dense_code();
    let plan = code
        .systematic(&code.default_information_set())
        .expect("valid");
    let bytes = Gf5::BYTES;
    let z = Elem::<Gf5>::ZERO;
    let mut workspace = code.workspace().expect("prepares");
    let mut encode_ws = plan.encoder_workspace().expect("prepares");
    let ws = &mut workspace;
    let encode_ws = &mut encode_ws;
    let (code, plan) = (&code, &plan);
    assert_panics(vec![
        (
            "DenseCode::contains: word has length 3, expected 4".to_owned(),
            Box::new(|| {
                let _ = code.contains(&[z; 3], &mut code.workspace().expect("prepares"));
            }),
        ),
        (
            "DenseCode::syndrome_into: word has length 5, expected 4".to_owned(),
            Box::new(|| {
                let _ = code.syndrome_into(&[z; 5], &mut [z; 2], &mut code.workspace().unwrap());
            }),
        ),
        (
            "DenseCode::syndrome_into: output has length 3, expected the check count 2".to_owned(),
            Box::new(|| {
                let _ = code.syndrome_into(&[z; 4], &mut [z; 3], &mut code.workspace().unwrap());
            }),
        ),
        (
                            format!(
                    "DenseCode::contains_packed: word has {} bytes, expected {}",
                    3 * bytes,
                    4 * bytes
                ),
            Box::new(|| {
                let _ = code.contains_packed(&vec![0; 3 * bytes], &mut code.workspace().unwrap());
            }),
        ),
        (
                            format!(
                    "DenseCode::syndrome_into_packed: word has {} bytes, expected {}",
                    5 * bytes,
                    4 * bytes
                ),
            Box::new(|| {
                let _ = code.syndrome_into_packed(
                    &vec![0; 5 * bytes],
                    &mut vec![0; 2 * bytes],
                    &mut code.workspace().unwrap(),
                );
            }),
        ),
        (
                            format!(
                    "DenseCode::syndrome_into_packed: output has {} bytes, expected {}",
                    bytes,
                    2 * bytes
                ),
            Box::new(move || {
                let _ = code.syndrome_into_packed(&vec![0; 4 * bytes], &mut vec![0; bytes], ws);
            }),
        ),
        (
            "SystematicEncoder::extract_into: word has length 3, expected the code length 4".to_owned(),
            Box::new(|| plan.extract_into(&[z; 3], &mut [z; 2])),
        ),
        (
            "SystematicEncoder::extract_into: output has length 1, expected the information-set size 2".to_owned(),
            Box::new(|| plan.extract_into(&[z; 4], &mut [z; 1])),
        ),
        (
            "SystematicEncoder::encode_into_packed: message has length 3, expected the information-set size 2".to_owned(),
            Box::new(|| plan.encode_into_packed(&[z; 3], &mut vec![0; 4 * bytes])),
        ),
        (
                            format!(
                    "SystematicEncoder::encode_into_packed: output has {} bytes, expected {}",
                    3 * bytes,
                    4 * bytes
                ),
            Box::new(|| plan.encode_into_packed(&[z; 2], &mut vec![0; 3 * bytes])),
        ),
        (
                            format!(
                    "SystematicEncoder::encode_packed_into: message has {} bytes, expected {}",
                    bytes,
                    2 * bytes
                ),
            Box::new(|| plan.encode_packed_into(&vec![0; bytes], &mut vec![0; 4 * bytes])),
        ),
        (
                            format!(
                    "SystematicEncoder::encode_packed_into: output has {} bytes, expected {}",
                    5 * bytes,
                    4 * bytes
                ),
            Box::new(|| plan.encode_packed_into(&vec![0; 2 * bytes], &mut vec![0; 5 * bytes])),
        ),
        (
            "SystematicEncoder::encode_into: message has length 1, expected the information-set size 2".to_owned(),
            Box::new(|| {
                let mut ws = plan.encoder_workspace().unwrap();
                let _ = plan.encode_into(&[z; 1], &mut [z; 4], &mut ws);
            }),
        ),
        (
            "SystematicEncoder::encode_into: output has length 5, expected the code length 4".to_owned(),
            Box::new(move || {
                let _ = plan.encode_into(&[z; 2], &mut [z; 5], encode_ws);
            }),
        ),
    ]);
}
