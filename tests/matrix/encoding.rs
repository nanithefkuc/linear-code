//! Information sets, systematic plans, extraction, and endpoint encoders.
//!
//! Encoded words are checked against membership, the projection contract
//! (`output[information[j]] == message[j]`) probed by unit messages, and
//! hand-computed fixtures. Wrong-count/duplicate/out-of-range information
//! sets are structural panics and tested as such.

use crate::common;

use common::{enumerate_codewords, prime_alphabet};
use fgf::{Elem, FiniteField};
use gfm::dense::Matrix;
use linear_code::code::{Code, Dimension, Encoder, FullCode, Membership, ZeroCode};
use linear_code::error::CodeError;
use linear_code::matrix::DenseCode;

type Gf2 = FiniteField<2, 1>;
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

fn e2(value: u64) -> Elem<Gf2> {
    Elem::<Gf2>::from_residue(value).expect("residue below 2")
}

fn e5(value: u64) -> Elem<Gf5> {
    Elem::<Gf5>::from_residue(value).expect("residue below 5")
}

/// Unit-message probes: the systematic projection contract, coordinate by
/// coordinate, plus membership of every encoded probe.
fn assert_systematic_projection<F: fgf::FieldBuffer>(code: &DenseCode<F>, information: &[usize]) {
    let plan = code.systematic(information).expect("valid information set");
    assert_eq!(
        plan.information_set(),
        information,
        "requested order preserved"
    );
    let dimension = code.dimension();
    for j in 0..dimension {
        let mut message = vec![Elem::<F>::ZERO; dimension];
        message[j] = Elem::<F>::ONE;
        let mut encoded = vec![Elem::<F>::ZERO; code.length()];
        let mut enc_ws = plan.encoder_workspace().expect("infallible");
        plan.encode_into(&message, &mut encoded, &mut enc_ws)
            .expect("infallible");
        assert_eq!(encoded[information[j]], Elem::<F>::ONE, "projection at {j}");
        for (position, &coordinate) in information.iter().enumerate() {
            if position != j {
                assert_eq!(
                    encoded[coordinate],
                    Elem::<F>::ZERO,
                    "projection at {position}"
                );
            }
        }
        let mut membership_ws = code.workspace().expect("prepares");
        assert!(
            code.contains(&encoded, &mut membership_ws).expect("query"),
            "encoded probe {j} lies in the code"
        );
    }
}

/// Default information sets: ascending, distinct, right-sized, and usable;
/// the projection contract holds through the derived plan.
#[test]
fn default_information_sets_are_ordered_and_usable() {
    let even_weight = DenseCode::from_generator(matrix_from_elems(&[
        vec![e2(1), e2(1), e2(0)],
        vec![e2(0), e2(1), e2(1)],
    ]))
    .expect("valid");
    let info = even_weight.default_information_set();
    assert_eq!(info, vec![0, 1], "ascending column rank profile");
    assert_systematic_projection(&even_weight, &info);

    // Repetition-like k=1 code over GF(5): mixed magnitudes, odd arithmetic.
    let repetition =
        DenseCode::from_generator(matrix_from_elems(&[vec![e5(1), e5(2), e5(3)]])).expect("valid");
    let info = repetition.default_information_set();
    assert_eq!(info, vec![0]);
    assert_systematic_projection(&repetition, &info);

    // A check-presented code: the default set is the complement of the
    // check system's column rank profile. H = [[1,1,0],[0,1,1],[1,0,1]] has
    // pivot columns {0,1}, so the free coordinate is {2}.
    let redundant = DenseCode::from_parity_check(matrix_from_elems(&[
        vec![e2(1), e2(1), e2(0)],
        vec![e2(0), e2(1), e2(1)],
        vec![e2(1), e2(0), e2(1)],
    ]))
    .expect("valid");
    assert_eq!(redundant.dimension(), 1);
    assert_eq!(redundant.default_information_set(), vec![2]);
    assert_systematic_projection(&redundant, &[2]);

    // Full enumeration agreement for the even-weight code.
    let alphabet = prime_alphabet::<2>();
    let plan = even_weight
        .systematic(&even_weight.default_information_set())
        .expect("valid");
    let codewords = enumerate_codewords(&plan, &alphabet);
    assert_eq!(
        codewords,
        vec![
            vec![e2(0), e2(0), e2(0)],
            vec![e2(0), e2(1), e2(1)],
            vec![e2(1), e2(0), e2(1)],
            vec![e2(1), e2(1), e2(0)],
        ],
        "the even-weight code of length 3"
    );
}

/// Hand-computed systematic fixtures over an odd field, including the
/// reordered information set `[1, 2]` of the even-weight code.
#[test]
fn reordered_information_sets_encode_the_requested_coordinates() {
    let even_weight = DenseCode::from_generator(matrix_from_elems(&[
        vec![e2(1), e2(1), e2(0)],
        vec![e2(0), e2(1), e2(1)],
    ]))
    .expect("valid");

    // Information [1, 2]: G restricted there is [[1,0],[1,1]], nonsingular.
    let plan = even_weight
        .systematic(&[1, 2])
        .expect("nonsingular candidate");
    let mut word = vec![Elem::<Gf2>::ZERO; 3];
    let mut enc_ws = plan.encoder_workspace().expect("infallible");
    plan.encode_into(&[e2(1), e2(0)], &mut word, &mut enc_ws)
        .expect("infallible");
    // T = G_I⁻¹·G = [[1,1,0],[1,0,1]]; m=(1,0) selects row 0.
    assert_eq!(word, vec![e2(1), e2(1), e2(0)]);
    assert_eq!(word[1], e2(1), "output[info[0]] == message[0]");
    assert_eq!(word[2], e2(0), "output[info[1]] == message[1]");

    // Odd characteristic, information [0, 1] of [[1,3,0],[0,1,1]]:
    // T = [[1,0,2],[0,1,1]]; m=(2,4) gives (2,4,3) = 2·r0 + 3·r1.
    let odd = DenseCode::from_generator(matrix_from_elems(&[
        vec![e5(1), e5(3), e5(0)],
        vec![e5(0), e5(1), e5(1)],
    ]))
    .expect("valid");
    let plan = odd.systematic(&[0, 1]).expect("nonsingular");
    let mut word = vec![Elem::<Gf5>::ZERO; 3];
    plan.encode_into(
        &[e5(2), e5(4)],
        &mut word,
        &mut plan.encoder_workspace().expect("i"),
    )
    .expect("infallible");
    assert_eq!(word, vec![e5(2), e5(4), e5(3)]);
    let mut membership = odd.workspace().expect("prepares");
    assert!(odd.contains(&word, &mut membership).expect("query"));

    // Extraction inverts encoding on the information coordinates.
    let mut message = vec![Elem::<Gf5>::ZERO; 2];
    plan.extract_into(&word, &mut message);
    assert_eq!(message, vec![e5(2), e5(4)]);
}

/// A singular correctly shaped candidate is a data-dependent outcome, not a
/// panic and not a silently accepted basis.
#[test]
fn singular_candidate_is_not_an_information_set() {
    // Columns 0 and 2 of [[1,1,0],[0,1,0]]: column 2 vanishes, so the
    // restricted generator is singular even though the shape is right.
    let code = DenseCode::from_generator(matrix_from_elems(&[
        vec![e2(1), e2(1), e2(0)],
        vec![e2(0), e2(1), e2(0)],
    ]))
    .expect("valid");
    assert_eq!(code.dimension(), 2);
    let error = code.systematic(&[0, 2]).expect_err("column 2 is zero");
    assert_eq!(error, CodeError::NotInformationSet);

    // The default information set never hits this path.
    let info = code.default_information_set();
    assert_eq!(info.len(), code.dimension());
    assert!(code.systematic(&info).is_ok());
}

/// Dependent generator rows do not become independent message coordinates:
/// the message space stays q^k, not q^rows.
#[test]
fn redundant_generators_keep_the_message_space_at_q_pow_k() {
    let code = DenseCode::from_generator(matrix_from_elems(&[
        vec![e5(1), e5(2), e5(0)],
        vec![e5(2), e5(4), e5(0)],
    ]))
    .expect("dependent rows are valid");
    assert_eq!(code.dimension(), 1);
    let info = code.default_information_set();
    assert_eq!(info, vec![0]);
    let plan = code.systematic(&info).expect("valid");
    let alphabet = prime_alphabet::<5>();
    let codewords = enumerate_codewords(&plan, &alphabet);
    assert_eq!(codewords.len(), 5, "q^k messages, not q^rows");
    // Scaling the single basis row by 3: m=3 selects 3·(1,2,0) = (3,1,0).
    let mut word = vec![Elem::<Gf5>::ZERO; 3];
    plan.encode_into(
        &[e5(3)],
        &mut word,
        &mut plan.encoder_workspace().expect("i"),
    )
    .expect("infallible");
    assert_eq!(word, vec![e5(3), e5(1), e5(0)]);
}

/// Endpoint encoders: the zero code maps the empty message to the zero
/// word; the full code copies; length zero works on both sides.
#[test]
fn endpoint_encoders_are_trivial_and_total() {
    let zero = ZeroCode::<Gf2>::new(4);
    let mut word = vec![e2(1); 4];
    Encoder::encoder_workspace(&zero).expect("infallible");
    zero.encode_into(&[], &mut word, &mut ())
        .expect("infallible");
    assert_eq!(word, vec![e2(0); 4]);

    let full = FullCode::<Gf2>::new(3);
    let message = [e2(1), e2(0), e2(1)];
    let mut word = [e2(0); 3];
    Encoder::encoder_workspace(&full).expect("infallible");
    full.encode_into(&message, &mut word, &mut ())
        .expect("infallible");
    assert_eq!(word, message);

    let zero_length = ZeroCode::<Gf2>::new(0);
    zero_length
        .encode_into(
            &[],
            &mut [],
            &mut Encoder::encoder_workspace(&zero_length).expect("i"),
        )
        .expect("infallible");
    let full_length = FullCode::<Gf2>::new(0);
    full_length
        .encode_into(
            &[],
            &mut [],
            &mut Encoder::encoder_workspace(&full_length).expect("i"),
        )
        .expect("infallible");

    // A dense systematic plan on the endpoints behaves identically.
    let dense_zero = DenseCode::from_generator(Matrix::<Gf2>::zeros(1, 3).expect("g")).expect("v");
    let plan = dense_zero.systematic(&[]).expect("empty information set");
    let mut word = vec![e2(1); 3];
    plan.encode_into(&[], &mut word, &mut plan.encoder_workspace().expect("i"))
        .expect("infallible");
    assert_eq!(word, vec![e2(0); 3]);
}

#[test]
#[should_panic(expected = "expected exactly the dimension")]
fn wrong_information_count_panics() {
    let code =
        DenseCode::from_generator(matrix_from_elems(&[vec![e2(1), e2(1), e2(1)]])).expect("valid");
    let _ = code.systematic(&[0, 1]);
}

#[test]
#[should_panic(expected = "repeated coordinate")]
fn repeated_information_coordinate_panics() {
    let code = DenseCode::from_generator(matrix_from_elems(&[
        vec![e2(1), e2(1), e2(0)],
        vec![e2(0), e2(1), e2(1)],
    ]))
    .expect("valid");
    let _ = code.systematic(&[1, 1]);
}

#[test]
#[should_panic(expected = "out of range")]
fn out_of_range_information_coordinate_panics() {
    let code =
        DenseCode::from_generator(matrix_from_elems(&[vec![e2(1), e2(1), e2(1)]])).expect("valid");
    let _ = code.systematic(&[3]);
}
