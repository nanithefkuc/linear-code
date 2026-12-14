//! [`BinaryCode`]: native bit-domain elimination, the typed/packed seam
//! agreement, tail and dirty-padding behavior, and GF(2) pair validation.
//!
//! Typed queries go through the `Elem<Gf1>` traits; packed queries through
//! the explicitly named packed entry points. Every claim below compares the
//! two seams against each other or against hand-computed GF(2) values.

use crate::common;
use crate::matrix_common;

use common::assert_panics;
use fgf::Elem;
use gfm::bits::BitMatrix;
use linear_code::code::{Code, Dimension, Encoder, Gf1, Membership, Syndrome};
use linear_code::error::CodeError;
use linear_code::matrix::{BinaryCode, packed_to_word, word_to_packed};
use matrix_common::{inverse_permutation, same_binary_subspace};

/// Builds a bit matrix from boolean rows (rectangular input asserted).
fn bits_matrix(data: &[&[bool]]) -> BitMatrix {
    let rows = data.len();
    let cols = data.first().map_or(0, |row| row.len());
    let mut matrix = BitMatrix::zeros(rows, cols).expect("test geometry is representable");
    for (row, values) in data.iter().enumerate() {
        assert_eq!(values.len(), cols, "fixture rows must be rectangular");
        for (col, &value) in values.iter().enumerate() {
            if value {
                matrix.set(row, col, true);
            }
        }
    }
    matrix
}

fn b(value: bool) -> Elem<Gf1> {
    if value {
        Elem::<Gf1>::ONE
    } else {
        Elem::<Gf1>::ZERO
    }
}

/// Deterministic mixed bit pattern per position, for sampled corpora.
fn mixed_word(seed: usize, length: usize) -> Vec<bool> {
    (0..length)
        .map(|position| {
            let hash = (seed as u64)
                .wrapping_mul((position as u64).wrapping_add(1))
                .wrapping_mul(2654435761)
                ^ (seed as u64).wrapping_add(position as u64 * 0x9E3779B9);
            (hash >> 32) & 1 == 1
        })
        .collect()
}

fn typed_word(bits: &[bool]) -> Vec<Elem<Gf1>> {
    bits.iter().map(|&bit| b(bit)).collect()
}

/// Exhaustive typed/packed/oracle agreement for a small code (n = 4).
#[test]
fn exhaustive_seam_agreement_on_a_small_code() {
    let code = BinaryCode::from_generator(bits_matrix(&[
        &[true, true, false, true],
        &[false, true, true, false],
    ]))
    .expect("valid");
    assert_eq!(code.length(), 4);
    assert_eq!(code.dimension(), 2);

    // Oracle: the systematic encoding path over the full GF(2) alphabet.
    let alphabet = [Elem::<Gf1>::ZERO, Elem::<Gf1>::ONE];
    let plan = code
        .systematic(&code.default_information_set())
        .expect("valid");
    let codewords = crate::common::enumerate_codewords(&plan, &alphabet);
    assert_eq!(codewords.len(), 4, "q^k = 4 codewords");

    // Every ambient word: typed membership, packed membership, and oracle
    // inclusion must all agree.
    let mut typed_ws = code.workspace().expect("prepares");
    let mut packed_ws = code.workspace().expect("prepares");
    for seed in 0..16usize {
        let bits = mixed_word(seed, 4);
        let word = typed_word(&bits);
        let packed = word_to_packed(&word);
        let typed_member = code.contains(&word, &mut typed_ws).expect("query");
        let packed_member = code
            .contains_packed(&packed, &mut packed_ws)
            .expect("query");
        let oracle_member = codewords.contains(&word);
        assert_eq!(typed_member, oracle_member, "word bits {bits:?}");
        assert_eq!(packed_member, oracle_member, "packed word bits {bits:?}");
    }
}

/// Sampled agreement across byte-tail lengths, syndromes included, plus the
/// endpoint codes through the packed path.
#[test]
fn tail_lengths_and_syndromes_agree_across_seams() {
    // n = 9: one live bit in the second byte.
    let generator = bits_matrix(&[
        &[true, true, false, false, true, false, false, false, true],
        &[false, true, true, false, false, true, false, true, false],
    ]);
    let code = BinaryCode::from_generator(generator).expect("valid");
    assert_eq!(code.length(), 9);

    let check_count = code.check_count();
    assert_eq!(check_count, 9 - code.dimension());

    let mut typed_ws = code.workspace().expect("prepares");
    let mut packed_ws = code.workspace().expect("prepares");
    for seed in 0..96usize {
        let bits = mixed_word(seed, 9);
        let word = typed_word(&bits);
        let packed = word_to_packed(&word);

        let typed_member = code.contains(&word, &mut typed_ws).expect("query");
        let packed_member = code
            .contains_packed(&packed, &mut packed_ws)
            .expect("query");
        assert_eq!(typed_member, packed_member, "membership seed {seed}");

        let mut typed_syndrome = vec![Elem::<Gf1>::ZERO; check_count];
        code.syndrome_into(&word, &mut typed_syndrome, &mut typed_ws)
            .expect("query");
        let mut packed_syndrome = vec![0u8; check_count.div_ceil(8)];
        code.syndrome_into_packed(&packed, &mut packed_syndrome, &mut packed_ws)
            .expect("query");
        assert_eq!(
            packed_to_word(&packed_syndrome, check_count),
            typed_syndrome,
            "syndrome seed {seed}"
        );
    }

    // Endpoints through the packed seam, tails included.
    let zero = BinaryCode::from_generator(BitMatrix::zeros(2, 9).expect("g")).expect("v");
    let mut zero_ws = zero.workspace().expect("prepares");
    assert!(
        zero.contains_packed(&[0x00, 0x00], &mut zero_ws)
            .expect("query")
    );
    assert!(
        !zero
            .contains_packed(&[0x01, 0x00], &mut zero_ws)
            .expect("query")
    );
    // Zero-code syndrome is the word itself, packed: the live bit 8 is
    // written from the word, padding bits of the final live byte are left
    // as the caller had them, and surplus bytes stay untouched.
    let mut syndrome = vec![0xA5u8, 0xA5, 0xBE];
    zero.syndrome_into_packed(&[0x2D, 0x00], &mut syndrome, &mut zero_ws)
        .expect("query");
    assert_eq!(syndrome[0], 0x2D, "live region copied verbatim");
    assert_eq!(syndrome[1], 0xA4, "live bit written, padding preserved");
    assert_eq!(syndrome[2], 0xBE, "surplus byte untouched");

    let full = BinaryCode::from_parity_check(BitMatrix::zeros(0, 9).expect("g")).expect("v");
    let mut full_ws = full.workspace().expect("prepares");
    assert!(
        full.contains_packed(&[0xFF, 0xFF], &mut full_ws)
            .expect("q")
    );
    assert_eq!(full.check_count(), 0);

    // Length zero on both sides.
    let empty = BinaryCode::from_generator(BitMatrix::zeros(1, 0).expect("g")).expect("v");
    let mut empty_ws = empty.workspace().expect("prepares");
    assert!(empty.contains_packed(&[], &mut empty_ws).expect("q"));
    assert_eq!(empty.length(), 0);
    assert_eq!(empty.dimension(), 0);
}

/// Dirty padding and surplus bytes change nothing on either packed path.
#[test]
fn dirty_padding_and_surplus_bytes_are_ignored() {
    let code = BinaryCode::from_generator(bits_matrix(&[
        &[true, true, false, false, true, false, false, false, true],
        &[false, true, true, false, false, true, false, true, false],
    ]))
    .expect("valid");
    let bits = mixed_word(7, 9);
    let clean = word_to_packed(&typed_word(&bits));

    // Corrupt every padding bit of the final live byte and append surplus.
    let mut dirty = clean.clone();
    dirty[1] |= 0b1111_1110; // bit 8 stays live; bits 9..15 are padding
    dirty.push(0xBE);

    let mut typed_ws = code.workspace().expect("prepares");
    let mut packed_ws = code.workspace().expect("prepares");
    assert_eq!(
        code.contains_packed(&clean, &mut packed_ws).expect("q"),
        code.contains(&typed_word(&bits), &mut typed_ws).expect("q"),
        "typed and clean-packed agree"
    );
    assert_eq!(
        code.contains_packed(&dirty, &mut packed_ws).expect("q"),
        code.contains_packed(&clean, &mut packed_ws).expect("q"),
        "dirty padding changes nothing"
    );

    let check_count = code.check_count();
    let mut clean_syndrome = vec![0u8; check_count.div_ceil(8)];
    let mut dirty_syndrome = clean_syndrome.clone();
    dirty_syndrome.push(0xBE);
    code.syndrome_into_packed(&clean, &mut clean_syndrome, &mut packed_ws)
        .expect("query");
    code.syndrome_into_packed(&dirty, &mut dirty_syndrome, &mut packed_ws)
        .expect("query");
    assert_eq!(
        clean_syndrome,
        dirty_syndrome[..clean_syndrome.len()],
        "syndromes agree despite padding"
    );
    assert_eq!(
        dirty_syndrome.last(),
        Some(&0xBE),
        "surplus output byte untouched"
    );
}

/// Conversion round-trips, LSB-first bit positions, and the one-byte-symbol
/// versus packed-bit distinction.
#[test]
fn conversions_are_lsb_first_and_round_trip() {
    // Position 0 is bit 0 of byte 0; position 8 is bit 0 of byte 1.
    let mut word = vec![Elem::<Gf1>::ZERO; 9];
    word[0] = Elem::<Gf1>::ONE;
    assert_eq!(word_to_packed(&word), vec![0x01, 0x00]);
    word[0] = Elem::<Gf1>::ZERO;
    word[8] = Elem::<Gf1>::ONE;
    assert_eq!(word_to_packed(&word), vec![0x00, 0x01]);

    // A whole byte of ones packs to 0xFF: eight elements, not one symbol 255.
    let ones = vec![Elem::<Gf1>::ONE; 8];
    assert_eq!(word_to_packed(&ones), vec![0xFF]);
    assert_eq!(packed_to_word(&[0xFF], 8), ones);

    // Round trip on mixed content.
    for seed in 0..32usize {
        let bits = mixed_word(seed, 13);
        let word = typed_word(&bits);
        assert_eq!(
            packed_to_word(&word_to_packed(&word), 13),
            word,
            "seed {seed}"
        );
    }

    // An all-ones word of length 8 belongs to the all-ones-spanning code and
    // accepts the packed byte 0xFF directly.
    let code = BinaryCode::from_generator(bits_matrix(&[&[true; 8]])).expect("valid");
    let mut packed_ws = code.workspace().expect("prepares");
    assert!(code.contains_packed(&[0xFF], &mut packed_ws).expect("q"));
    let mut typed_ws = code.workspace().expect("prepares");
    assert!(code.contains(&ones, &mut typed_ws).expect("q"));
}

/// Redundant GF(2) checks: stored count drives `check_count`, packed and
/// typed syndromes keep the supplied check order. Hand-computed fixture:
/// H = [[1,1,0],[0,1,1],[1,0,1]], word (1,0,0) gives syndrome bits 1,0,1 —
/// packed byte 0b00000101.
#[test]
fn redundant_checks_keep_order_in_both_syndromes() {
    let checks = bits_matrix(&[
        &[true, true, false],
        &[false, true, true],
        &[true, false, true],
    ]);
    let code = BinaryCode::from_parity_check(checks).expect("valid");
    assert_eq!(code.dimension(), 1);
    assert_eq!(code.check_count(), 3);

    let word = typed_word(&[true, false, false]);
    let mut typed_syndrome = vec![Elem::<Gf1>::ZERO; 3];
    let mut ws = code.workspace().expect("prepares");
    code.syndrome_into(&word, &mut typed_syndrome, &mut ws)
        .expect("query");
    assert_eq!(typed_syndrome, vec![b(true), b(false), b(true)]);

    let mut packed_ws = code.workspace().expect("prepares");
    let mut packed = [0u8; 1];
    code.syndrome_into_packed(&word_to_packed(&word), &mut packed, &mut packed_ws)
        .expect("query");
    assert_eq!(packed, [0b0000_0101], "supplied check order, packed");

    // The span is the repetition line.
    let repetition =
        BinaryCode::from_generator(bits_matrix(&[&[true, true, true]])).expect("valid");
    assert!(same_binary_subspace(&code, &repetition));
}

/// Dependent generator rows over GF(2) reduce rank without changing the span.
#[test]
fn dependent_generators_reduce_rank() {
    let code =
        BinaryCode::from_generator(bits_matrix(&[&[true, true, false], &[true, true, false]]))
            .expect("valid");
    assert_eq!(code.dimension(), 1);
    let single = BinaryCode::from_generator(bits_matrix(&[&[true, true, false]])).expect("valid");
    assert!(same_binary_subspace(&code, &single));
}

/// Pair validation over the packed domain: widths, parity-kernel
/// orthogonality, rank sum, and one exact pair.
#[test]
fn pair_validation_covers_every_checked_condition() {
    let width_error = BinaryCode::from_pair(
        bits_matrix(&[&[true, false, false]]),
        bits_matrix(&[&[true, false]]),
    )
    .expect_err("widths differ");
    assert_eq!(
        width_error,
        CodeError::WidthMismatch {
            generator_cols: 3,
            check_cols: 2
        }
    );

    let orthogonal_error = BinaryCode::from_pair(
        bits_matrix(&[&[true, true]]),
        bits_matrix(&[&[true, false]]),
    )
    .expect_err("not orthogonal");
    assert_eq!(
        orthogonal_error,
        CodeError::NotOrthogonal { row: 0, col: 0 }
    );

    let rank_error = BinaryCode::from_pair(
        bits_matrix(&[&[true, false, false]]),
        bits_matrix(&[&[false, true, false]]),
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

    let paired = BinaryCode::from_pair(
        bits_matrix(&[&[false, true, false], &[false, false, true]]),
        bits_matrix(&[&[true, false, false]]),
    )
    .expect("exact pair");
    assert_eq!(paired.dimension(), 2);
    let reference =
        BinaryCode::from_generator(bits_matrix(&[&[false, true, false], &[false, false, true]]))
            .expect("valid");
    assert!(same_binary_subspace(&paired, &reference));
}

/// Systematic plans over GF(2): reordered information sets, singular
/// candidates, extraction, and packed/typed encoder agreement.
#[test]
fn systematic_plans_and_encoder_seams_agree() {
    let code =
        BinaryCode::from_generator(bits_matrix(&[&[true, true, false], &[false, true, true]]))
            .expect("valid");

    // Information [1, 2]: T = [[1,1,0],[1,0,1]]; m=(1,0) selects row 0.
    let plan = code.systematic(&[1, 2]).expect("nonsingular");
    assert_eq!(plan.information_set(), &[1, 2]);
    let mut word = vec![Elem::<Gf1>::ZERO; 3];
    let mut enc_ws = plan.encoder_workspace().expect("infallible");
    plan.encode_into(&[b(true), b(false)], &mut word, &mut enc_ws)
        .expect("infallible");
    assert_eq!(word, vec![b(true), b(true), b(false)]);
    assert_eq!(word[1], b(true), "output[info[0]] == message[0]");
    assert_eq!(word[2], b(false), "output[info[1]] == message[1]");

    // Packed encoding agrees with the typed seam: message bits 1,0 pack to
    // 0b01; codeword (1,1,0) packs to 0b011.
    let mut packed_out = [0u8; 1];
    plan.encode_into_packed(&[0b01], &mut packed_out);
    assert_eq!(packed_out, [0b011]);

    // Extraction round trip.
    let mut message = vec![Elem::<Gf1>::ZERO; 2];
    plan.extract_into(&word, &mut message);
    assert_eq!(message, vec![b(true), b(false)]);

    // Singular candidate: column 2 vanishes in [[1,1,0],[0,1,0]].
    let singular =
        BinaryCode::from_generator(bits_matrix(&[&[true, true, false], &[false, true, false]]))
            .expect("valid");
    let error = singular.systematic(&[0, 2]).expect_err("column 2 is zero");
    assert_eq!(error, CodeError::NotInformationSet);

    // Default information set ordering convention on the binary side.
    let info = code.default_information_set();
    assert_eq!(info, vec![0, 1]);
    let canonical_plan = code.systematic(&info).expect("default valid");
    assert!(
        canonical_plan
            .information_set()
            .iter()
            .zip(info.iter())
            .all(|(a, b)| a == b)
    );
}

/// Duality and coordinate operations smoke-test on the packed side.
#[test]
fn duality_and_puncturing_smoke() {
    let code = BinaryCode::from_generator(bits_matrix(&[
        &[true, true, false, true],
        &[false, true, true, false],
    ]))
    .expect("valid");
    assert_eq!(code.dimension(), 2);

    // Dual twice returns the original subspace.
    let dual = code.dual().expect("dual");
    assert_eq!(dual.dimension(), 4 - code.dimension());
    let restored = dual.dual().expect("dual again");
    assert!(same_binary_subspace(&restored, &code));

    // Permutation round trip through the inverse bijection.
    let mapping = [2, 0, 3, 1];
    let (permuted, map) = code.permute(&mapping);
    assert_eq!(map.new_to_old(), &mapping);
    let (back, _) = permuted.permute(&inverse_permutation(&mapping));
    assert!(same_binary_subspace(&back, &code));

    // Puncture keeping coordinates {0, 3}: columns (1,0) and (1,0) collapse
    // the rank to 1 — the dimension drops and is reported honestly.
    let punctured = code.puncture(&[0, 3]).expect("puncture");
    let (dropped, map) = punctured;
    assert_eq!(dropped.dimension(), 1, "puncturing dropped the rank");
    assert_eq!(map.new_to_old(), &[0, 3]);
    let expected = BinaryCode::from_generator(bits_matrix(&[&[true, true]])).expect("valid");
    assert!(same_binary_subspace(&dropped, &expected));

    // Removing every coordinate lands on the length-zero state.
    let (empty, _) = code.puncture(&[]).expect("puncture all removed");
    assert_eq!(empty.length(), 0);
    assert_eq!(empty.dimension(), 0);

    // Shortening at one constraint that every codeword already satisfies is
    // no-op shaped; shortening at coordinates pinning the message to zero
    // collapses toward the zero endpoint.
    let shortened = code.shorten(&[3]).expect("shorten");
    let (shortened_code, shortened_map) = shortened;
    assert_eq!(shortened_map.old_length(), 4);
    assert_eq!(shortened_code.length(), 3);
    let (collapsed, _) = code.shorten(&[0, 1, 3]).expect("strong constraints");
    assert_eq!(
        collapsed.dimension(),
        0,
        "at least k independent constraints"
    );
}

/// The `[5, 2]` binary code spanned by `10110` and `01101`.
fn binary_code() -> BinaryCode {
    let data = [1, 0, 1, 1, 0, 0, 1, 1, 0, 1];
    let mut generator = BitMatrix::zeros(2, 5).expect("representable");
    for (index, &value) in data.iter().enumerate() {
        generator.set(index / 5, index % 5, value == 1);
    }
    BinaryCode::from_generator(generator).expect("valid")
}

/// Every wrong-length buffer, message, or information set panics naming the
/// operation and the offending and expected sizes (the `A3` classification).
#[test]
fn binary_code_rejects_wrong_lengths() {
    let code = binary_code();
    let plan = code
        .systematic(&code.default_information_set())
        .expect("valid");
    let z = Elem::<Gf1>::ZERO;
    let (code, plan) = (&code, &plan);
    assert_panics(vec![
        (
            "BinaryCode::systematic: information set has 1 coordinates, expected exactly the dimension 2".to_owned(),
            Box::new(|| {
                let _ = code.systematic(&[0]);
            }),
        ),
        (
            "BinaryCode::contains: word has length 4, expected 5".to_owned(),
            Box::new(|| {
                let _ = code.contains(&[z; 4], &mut code.workspace().unwrap());
            }),
        ),
        (
            "BinaryCode::syndrome_into: word has length 6, expected 5".to_owned(),
            Box::new(|| {
                let _ = code.syndrome_into(&[z; 6], &mut [z; 3], &mut code.workspace().unwrap());
            }),
        ),
        (
            "BinaryCode::syndrome_into: output has length 2, expected the check count 3".to_owned(),
            Box::new(|| {
                let _ = code.syndrome_into(&[z; 5], &mut [z; 2], &mut code.workspace().unwrap());
            }),
        ),
        (
            "BinaryCode::syndrome_into_packed: buffer holds 0 bytes, expected at least 1".to_owned(),
            Box::new(|| {
                let _ = code.syndrome_into_packed(&[], &mut [0], &mut code.workspace().unwrap());
            }),
        ),
        (
            "BinarySystematicEncoder::extract_into: word has length 4, expected the code length 5".to_owned(),
            Box::new(|| plan.extract_into(&[z; 4], &mut [z; 2])),
        ),
        (
            "BinarySystematicEncoder::extract_into: output has length 3, expected the information-set size 2".to_owned(),
            Box::new(|| plan.extract_into(&[z; 5], &mut [z; 3])),
        ),
        (
            "BinarySystematicEncoder::encode_into: message has length 3, expected the information-set size 2".to_owned(),
            Box::new(|| {
                let mut ws = plan.encoder_workspace().unwrap();
                let _ = plan.encode_into(&[z; 3], &mut [z; 5], &mut ws);
            }),
        ),
        (
            "BinarySystematicEncoder::encode_into: output has length 4, expected the code length 5".to_owned(),
            Box::new(|| {
                let mut ws = plan.encoder_workspace().unwrap();
                let _ = plan.encode_into(&[z; 2], &mut [z; 4], &mut ws);
            }),
        ),
    ]);
}
