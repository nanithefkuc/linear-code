//! Feature-independent interface contracts: the endpoint codes, [`Closure`]
//! dispatch, the decoder trait conventions exercised through test-local
//! brute-force implementors, and [`CoordinateMap`] semantics.
//!
//! This binary never imports `gfm` or the `matrix` module: it compiles and
//! passes under `--no-default-features`, which is the proof that the
//! capability split, the decoder calling conventions, and the coordinate
//! mappings stand on their own.

mod common;

use core::convert::Infallible;

use common::assert_panics;

use fgf::Elem;
use linear_code::code::{
    Closure, Code, Dimension, Encoder, FamilyWorkspace, FullCode, Gf1, IncrementalSyndrome,
    Membership, Symbol, Syndrome, ZeroCode,
};
use linear_code::decode::{ErasureDecoder, UniqueDecoder};
use linear_code::error::CodeError;
use linear_code::operations::CoordinateMap;

fn e(value: u64) -> Elem<Gf1> {
    match value {
        0 => Elem::<Gf1>::ZERO,
        1 => Elem::<Gf1>::ONE,
        _ => panic!("residue below 2, got {value}"),
    }
}

/// A toy family code of length 3 over GF(2) whose only codewords are the
/// two constant words: membership follows from `c0 = c1 = c2`, and the
/// syndrome presentation is the pair of checks `c0+c1` and `c1+c2`.
///
/// Only [`Code`], [`Membership`], and [`Syndrome`] are implemented — no
/// dimension, no encoder, no matrices.
#[derive(Clone)]
struct ToyParity;

impl Code for ToyParity {
    type Field = Gf1;

    fn length(&self) -> usize {
        3
    }
}

impl Membership for ToyParity {
    type Workspace = ();
    type Error = Infallible;

    fn membership_workspace(&self) -> Result<(), Infallible> {
        Ok(())
    }

    fn contains(&self, word: &[Elem<Gf1>], _workspace: &mut ()) -> Result<bool, Infallible> {
        assert_eq!(word.len(), 3, "ToyParity::contains: wrong word length");
        Ok(word[0] == word[1] && word[1] == word[2])
    }
}

impl Syndrome for ToyParity {
    type Workspace = ();
    type Error = Infallible;

    fn check_count(&self) -> usize {
        2
    }

    fn syndrome_workspace(&self) -> Result<(), Infallible> {
        Ok(())
    }

    fn syndrome_into(
        &self,
        word: &[Elem<Gf1>],
        out: &mut [Elem<Gf1>],
        _workspace: &mut (),
    ) -> Result<(), Infallible> {
        assert_eq!(word.len(), 3, "ToyParity::syndrome_into: wrong word length");
        assert_eq!(
            out.len(),
            2,
            "ToyParity::syndrome_into: wrong output length"
        );
        out[0] = word[0].add(word[1]);
        out[1] = word[1].add(word[2]);
        Ok(())
    }
}

impl IncrementalSyndrome for ToyParity {
    fn update_syndrome_into(
        &self,
        coordinate: usize,
        delta: Elem<Gf1>,
        syndrome: &mut [Elem<Gf1>],
        _workspace: &mut (),
    ) -> Result<(), Infallible> {
        assert!(coordinate < 3, "ToyParity::update_syndrome_into: bad coord");
        assert_eq!(
            syndrome.len(),
            2,
            "ToyParity::update_syndrome_into: wrong syndrome length"
        );
        if coordinate == 0 || coordinate == 1 {
            syndrome[0] = syndrome[0].add(delta);
        }
        if coordinate == 1 || coordinate == 2 {
            syndrome[1] = syndrome[1].add(delta);
        }
        Ok(())
    }
}

/// The error of the brute-force test decoders: a data-dependent outcome.
#[derive(Debug, PartialEq, Eq)]
enum OracleError {
    NoConsistentCodeword,
}

/// A test-local [`ErasureDecoder`] and [`UniqueDecoder`] over [`ToyParity`]:
/// it scans the two constant codewords and commits only on success, exactly
/// following the interface's mutation and failure rules. This is the
/// downstream-implementor evidence the interface review asks for — the
/// decoder needs nothing but `Code` and a small workspace, and the report is
/// a plain owned value.
struct BruteToy {
    code: ToyParity,
}

/// Shared body: find the constant codeword agreeing with every survivor.
fn recover_constant(
    received: &[Elem<Gf1>],
    erased: &[usize],
    out: &mut [Elem<Gf1>],
) -> Result<usize, OracleError> {
    assert_eq!(received.len(), 3, "received must be a full word");
    assert_eq!(out.len(), 3, "output must be a full word");
    let mut is_erased = [false; 3];
    for &coordinate in erased {
        assert!(
            coordinate < 3,
            "erased coordinate out of range: {coordinate}"
        );
        assert!(
            !is_erased[coordinate],
            "repeated erased coordinate {coordinate}"
        );
        is_erased[coordinate] = true;
    }
    for candidate in [Elem::<Gf1>::ZERO, Elem::<Gf1>::ONE] {
        let consistent = (0..3).all(|i| is_erased[i] || received[i] == candidate);
        if consistent {
            for slot in out.iter_mut() {
                *slot = candidate;
            }
            return Ok(erased.len());
        }
    }
    // `out` is untouched on failure.
    Err(OracleError::NoConsistentCodeword)
}

impl ErasureDecoder for BruteToy {
    type Code = ToyParity;
    type Workspace = ();
    type Error = OracleError;
    type Report = usize;

    fn code(&self) -> &Self::Code {
        &self.code
    }

    fn erasure_workspace(&self) -> Result<(), OracleError> {
        Ok(())
    }

    fn recover_into(
        &self,
        received: &[Symbol<Self::Code>],
        erased: &[usize],
        out: &mut [Symbol<Self::Code>],
        _workspace: &mut (),
    ) -> Result<usize, OracleError> {
        recover_constant(received, erased, out)
    }
}

impl UniqueDecoder for BruteToy {
    type Code = ToyParity;
    type Workspace = ();
    type Error = OracleError;
    type Report = usize;

    fn code(&self) -> &Self::Code {
        &self.code
    }

    fn decode_workspace(&self) -> Result<(), OracleError> {
        Ok(())
    }

    fn decode_into(
        &self,
        received: &[Symbol<Self::Code>],
        erased: &[usize],
        out: &mut [Symbol<Self::Code>],
        _workspace: &mut (),
    ) -> Result<usize, OracleError> {
        recover_constant(received, erased, out)
    }
}

/// Endpoint capabilities, including length zero and the structural panics.
#[test]
fn endpoint_capabilities_and_boundaries() {
    let zero = ZeroCode::<Gf1>::new(3);
    let full = FullCode::<Gf1>::new(3);
    assert_eq!(zero.length(), 3);
    assert_eq!(zero.dimension(), 0);
    assert_eq!(full.dimension(), 3);

    Membership::membership_workspace(&zero).expect("infallible");
    assert!(zero.contains(&[e(0); 3], &mut ()).expect("infallible"));
    assert!(!zero.contains(&[e(0), e(0), e(1)], &mut ()).expect("i"));
    assert!(full.contains(&[e(1); 3], &mut ()).expect("i"));

    // The zero code's syndrome is the word itself (identity checks); the
    // full code has no checks at all.
    let mut syndrome = vec![e(0); zero.check_count()];
    zero.syndrome_into(&[e(1), e(0), e(0)], &mut syndrome, &mut ())
        .expect("infallible");
    assert_eq!(syndrome, vec![e(1), e(0), e(0)]);
    assert_eq!(full.check_count(), 0);
    full.syndrome_into(&[e(1); 3], &mut [], &mut ())
        .expect("infallible");

    // Length zero on both sides, with empty words and empty syndromes.
    let zero0 = ZeroCode::<Gf1>::new(0);
    let full0 = FullCode::<Gf1>::new(0);
    Membership::membership_workspace(&zero0).expect("infallible");
    assert!(zero0.contains(&[], &mut ()).expect("infallible"));
    assert!(full0.contains(&[], &mut ()).expect("infallible"));
    zero0
        .syndrome_into(&[], &mut [], &mut ())
        .expect("infallible");
    full0
        .syndrome_into(&[], &mut [], &mut ())
        .expect("infallible");

    // Encoders: the zero code maps the empty message to the zero word; the
    // full code copies the message.
    let mut word = vec![e(1); 3];
    zero.encode_into(&[], &mut word, &mut ())
        .expect("infallible");
    assert_eq!(word, vec![e(0); 3]);
    full.encode_into(&[e(1), e(0), e(1)], &mut word, &mut ())
        .expect("infallible");
    assert_eq!(word, vec![e(1), e(0), e(1)]);
}

#[test]
#[should_panic(expected = "expected 3")]
fn wrong_word_length_panics_with_context() {
    let zero = ZeroCode::<Gf1>::new(3);
    Membership::membership_workspace(&zero).expect("infallible");
    let _ = zero.contains(&[e(0), e(0)], &mut ());
}

#[test]
#[should_panic(expected = "message")]
fn wrong_message_length_panics_with_context() {
    let full = FullCode::<Gf1>::new(3);
    let mut word = vec![e(0); 3];
    Encoder::encoder_workspace(&full).expect("infallible");
    let _ = full.encode_into(&[e(1)], &mut word, &mut ());
}

/// [`Closure`] dispatch: capabilities transfer from the family member, the
/// endpoints resolve structurally, and a workspace prepared for one variant
/// is structural misuse against another.
#[test]
fn closure_dispatches_capabilities_by_variant() {
    let family = Closure::Family(ToyParity);
    let zero: Closure<ToyParity> = Closure::Zero(ZeroCode::new(3));
    let full: Closure<ToyParity> = Closure::Full(FullCode::new(3));

    assert_eq!(family.length(), 3);
    assert_eq!(zero.length(), 3);
    assert_eq!(full.length(), 3);
    // The family member implements no `Dimension`, so the closure exposes
    // none either; the endpoints' own dimensions are structural.
    let mut family_ws = Membership::membership_workspace(&family).expect("family prepares");
    assert!(
        family
            .contains(&[e(1), e(1), e(1)], &mut family_ws)
            .expect("infallible")
    );
    assert!(
        !family
            .contains(&[e(1), e(0), e(1)], &mut family_ws)
            .expect("infallible")
    );

    let mut trivial = Membership::membership_workspace(&zero).expect("endpoint prepares");
    assert!(zero.contains(&[e(0); 3], &mut trivial).expect("infallible"));
    assert!(!zero.contains(&[e(1); 3], &mut trivial).expect("infallible"));
    assert!(full.contains(&[e(1); 3], &mut trivial).expect("infallible"));

    // Syndrome dispatch through the same wrapper.
    let mut syndrome = vec![e(0); family.check_count()];
    family
        .syndrome_into(&[e(1), e(0), e(0)], &mut syndrome, &mut family_ws)
        .expect("infallible");
    assert_eq!(syndrome, vec![e(1), e(0)]);
    assert_eq!(zero.check_count(), 3);
    let mut zero_syndrome = vec![e(0); 3];
    zero.syndrome_into(&[e(1), e(0), e(0)], &mut zero_syndrome, &mut trivial)
        .expect("infallible");
    assert_eq!(zero_syndrome, vec![e(1), e(0), e(0)]);
    assert_eq!(full.check_count(), 0);
}

#[test]
#[should_panic(expected = "workspace")]
fn closure_workspace_variant_mismatch_panics() {
    let family = Closure::Family(ToyParity);
    // A trivial workspace against a family variant is API misuse.
    let mut wrong = FamilyWorkspace::Trivial;
    let _ = family.contains(&[e(1); 3], &mut wrong);
}

#[test]
#[should_panic(expected = "workspace")]
fn closure_family_workspace_against_endpoint_panics() {
    let zero: Closure<ToyParity> = Closure::Zero(ZeroCode::new(3));
    let mut wrong = FamilyWorkspace::Family(());
    let _ = zero.contains(&[e(0); 3], &mut wrong);
}

/// The shared hard-decoder conventions: unordered erasure sets, ignored
/// erased-slot values, owned reports, and output preservation on failure.
#[test]
fn decoder_conventions_hold_for_a_test_local_implementor() {
    let decoder = BruteToy { code: ToyParity };
    ErasureDecoder::erasure_workspace(&decoder).expect("infallible");

    // Recover (1,1,1) from the lone survivor, with garbage in the erased
    // slots and the erasure list deliberately unordered.
    let mut out = [e(0); 3];
    let report = decoder
        .recover_into(&[e(0), e(1), e(0)], &[2, 0], &mut out, &mut ())
        .expect("survivor determines the codeword");
    assert_eq!(report, 2, "the report is an owned value");
    assert_eq!(out, [e(1); 3]);

    // The unique decoder mirrors the convention.
    let mut out = [e(0); 3];
    let report = decoder
        .decode_into(&[e(0), e(0), e(1)], &[2], &mut out, &mut ())
        .expect("survivors (0,1) fix the zero word");
    assert_eq!(report, 1);
    assert_eq!(out, [e(0); 3]);

    // Inconsistent survivors are a data-dependent failure and the output
    // keeps its prior contents.
    let sentinel = [e(1), e(0), e(1)];
    let mut out = sentinel;
    let outcome = decoder.recover_into(&[e(0), e(1), e(0)], &[0], &mut out, &mut ());
    assert_eq!(outcome, Err(OracleError::NoConsistentCodeword));
    assert_eq!(out, sentinel, "failure preserves the output");

    // No erasures at all: a received codeword round-trips; a non-codeword
    // fails without touching the output.
    let mut out = [e(0); 3];
    decoder
        .recover_into(&[e(1), e(1), e(1)], &[], &mut out, &mut ())
        .expect("the received word is a codeword");
    assert_eq!(out, [e(1), e(1), e(1)]);
    let mut out = sentinel;
    let outcome = decoder.recover_into(&[e(1), e(0), e(0)], &[], &mut out, &mut ());
    assert!(outcome.is_err());
    assert_eq!(out, sentinel);
}

/// Recoverability is code-dependent: the full space accepts any erasure
/// pattern, the zero code accepts none that contradicts it.
#[test]
fn recoverability_is_code_dependent() {
    // Over the full code every survivor pattern extends to a codeword: the
    // erased slots are filled with zero and the call always succeeds.
    struct BruteFull {
        code: FullCode<Gf1>,
    }
    impl ErasureDecoder for BruteFull {
        type Code = FullCode<Gf1>;
        type Workspace = ();
        type Error = OracleError;
        type Report = usize;

        fn code(&self) -> &Self::Code {
            &self.code
        }

        fn erasure_workspace(&self) -> Result<(), OracleError> {
            Ok(())
        }

        fn recover_into(
            &self,
            received: &[Symbol<Self::Code>],
            erased: &[usize],
            out: &mut [Symbol<Self::Code>],
            _workspace: &mut (),
        ) -> Result<usize, OracleError> {
            assert_eq!(received.len(), 3, "received must be a full word");
            assert_eq!(out.len(), 3, "output must be a full word");
            for slot in out.iter_mut() {
                *slot = Elem::<Gf1>::ZERO;
            }
            for (position, value) in received.iter().enumerate() {
                if !erased.contains(&position) {
                    out[position] = *value;
                }
            }
            Ok(erased.len())
        }
    }
    let decoder = BruteFull {
        code: FullCode::new(3),
    };
    decoder.erasure_workspace().expect("infallible");
    let mut out = [e(0); 3];
    decoder
        .recover_into(&[e(1), e(0), e(1)], &[0, 1, 2], &mut out, &mut ())
        .expect("every word is a codeword of the full space");
    assert_eq!(out, [e(0); 3], "erased slots are filled, not trusted");

    // Over the zero code any nonzero survivor is inconsistent.
    struct BruteZero {
        code: ZeroCode<Gf1>,
    }
    impl ErasureDecoder for BruteZero {
        type Code = ZeroCode<Gf1>;
        type Workspace = ();
        type Error = OracleError;
        type Report = usize;

        fn code(&self) -> &Self::Code {
            &self.code
        }

        fn erasure_workspace(&self) -> Result<(), OracleError> {
            Ok(())
        }

        fn recover_into(
            &self,
            received: &[Symbol<Self::Code>],
            erased: &[usize],
            out: &mut [Symbol<Self::Code>],
            _workspace: &mut (),
        ) -> Result<usize, OracleError> {
            assert_eq!(received.len(), 3, "received must be a full word");
            assert_eq!(out.len(), 3, "output must be a full word");
            if received.iter().all(|value| value.is_zero()) {
                for slot in out.iter_mut() {
                    *slot = Elem::<Gf1>::ZERO;
                }
                Ok(erased.len())
            } else {
                Err(OracleError::NoConsistentCodeword)
            }
        }
    }
    let decoder = BruteZero {
        code: ZeroCode::new(3),
    };
    decoder.erasure_workspace().expect("infallible");
    let mut out = [e(1); 3];
    let outcome = decoder.recover_into(&[e(0), e(1), e(0)], &[1], &mut out, &mut ());
    assert!(outcome.is_err(), "a nonzero survivor admits no codeword");
    assert_eq!(out, [e(1); 3], "failure preserves the output");
}

#[test]
#[should_panic(expected = "repeated erased coordinate")]
fn decoder_repeated_erasure_panics() {
    let decoder = BruteToy { code: ToyParity };
    ErasureDecoder::erasure_workspace(&decoder).expect("infallible");
    let mut out = [e(0); 3];
    let _ = decoder.recover_into(&[e(1); 3], &[1, 1], &mut out, &mut ());
}

#[test]
#[should_panic(expected = "out of range")]
fn decoder_out_of_range_erasure_panics() {
    let decoder = BruteToy { code: ToyParity };
    ErasureDecoder::erasure_workspace(&decoder).expect("infallible");
    let mut out = [e(0); 3];
    let _ = decoder.recover_into(&[e(1); 3], &[3], &mut out, &mut ());
}

#[test]
#[should_panic(expected = "full word")]
fn decoder_wrong_length_panics() {
    let decoder = BruteToy { code: ToyParity };
    ErasureDecoder::erasure_workspace(&decoder).expect("infallible");
    let mut out = [e(0); 3];
    let _ = decoder.recover_into(&[e(1), e(1)], &[], &mut out, &mut ());
}

/// [`CoordinateMap`]: the general constructor, the policy constructors,
/// gather/scatter semantics, and structural misuse.
#[test]
fn coordinate_maps_validate_and_transfer_words() {
    // The general constructor accepts any distinct in-range subset in any
    // order.
    let map = CoordinateMap::new(5, vec![3, 0, 2]);
    assert_eq!(map.old_length(), 5);
    assert_eq!(map.new_length(), 3);
    assert_eq!(map.new_to_old(), &[3, 0, 2]);

    // Policy constructors: puncture keeps the caller's order; shortening
    // takes the ascending complement of an arbitrarily ordered removal
    // list; permutation is a validated bijection.
    assert_eq!(
        CoordinateMap::puncture(&[3, 0, 2], 5).new_to_old(),
        &[3, 0, 2]
    );
    let removed = CoordinateMap::shorten(&[4, 2], 5);
    assert_eq!(removed.new_to_old(), &[0, 1, 3]);
    assert_eq!(CoordinateMap::identity(4).new_to_old(), &[0, 1, 2, 3]);
    let permutation = CoordinateMap::permute(&[2, 0, 1], 3);
    assert_eq!(permutation.new_to_old(), &[2, 0, 1]);

    // Gather follows the map; scatter places retained entries and writes
    // zero everywhere else, so scatter after gather round-trips the
    // retained coordinates and zeroes the rest.
    let word = vec![e(1), e(0), e(1), e(1), e(0)];
    let mut gathered = vec![e(0); 3];
    map.gather_into(&word, &mut gathered);
    assert_eq!(gathered, vec![e(1), e(1), e(1)], "coordinates 3, 0, 2");
    let mut scattered = vec![e(1); 5];
    map.scatter_into(&gathered, &mut scattered);
    assert_eq!(scattered, vec![e(1), e(0), e(1), e(1), e(0)]);

    // A shorten map scatters zeros into the removed positions, which is the
    // embedding shortening relies on.
    let mut scattered = vec![e(1); 5];
    removed.scatter_into(&[e(0), e(0), e(0)], &mut scattered);
    assert_eq!(scattered, vec![e(0); 5]);

    // The error type stays matchable and displayable for downstream
    // reporting.
    let error = CodeError::Capacity { rows: 1, cols: 2 };
    let rendered = format!("{error}");
    assert!(rendered.contains("(1, 2)"), "{rendered}");
    let _ = match error {
        CodeError::Capacity { .. } => "capacity",
        _ => "other",
    };
}

#[test]
#[should_panic(expected = "repeated coordinate")]
fn coordinate_map_repeated_coordinates_panics() {
    let _ = CoordinateMap::new(4, vec![1, 1]);
}

#[test]
#[should_panic(expected = "out of range")]
fn coordinate_map_out_of_range_panics() {
    let _ = CoordinateMap::new(4, vec![4]);
}

#[test]
#[should_panic(expected = "bijection")]
fn coordinate_map_non_bijective_permutation_panics() {
    let _ = CoordinateMap::permute(&[0, 1], 3);
}

#[test]
#[should_panic(expected = "expected the old length")]
fn coordinate_map_gather_length_panics() {
    let map = CoordinateMap::new(4, vec![0, 2]);
    let mut out = vec![e(0); 2];
    map.gather_into(&[e(0); 3], &mut out);
}

/// The [`Symbol`] alias is usable in generic downstream code without
/// forcing a `Sized` bound onto the code type.
fn membership_through_symbol<C: Membership>(
    code: &C,
    word: &[Symbol<C>],
    workspace: &mut C::Workspace,
) -> Result<bool, C::Error> {
    code.contains(word, workspace)
}

#[test]
fn symbol_alias_serves_generic_consumers() {
    let full = FullCode::<Gf1>::new(2);
    Membership::membership_workspace(&full).expect("infallible");
    assert!(membership_through_symbol(&full, &[e(1), e(0)], &mut ()).expect("i"));
    let zero = ZeroCode::<Gf1>::new(2);
    Membership::membership_workspace(&zero).expect("infallible");
    assert!(membership_through_symbol(&zero, &[e(0), e(0)], &mut ()).expect("i"));
    assert!(!membership_through_symbol(&zero, &[e(0), e(1)], &mut ()).expect("i"));
}

/// Endpoint values compare by length and describe themselves by length and
/// field; their syndrome workspaces and encoder views are the endpoint
/// itself.
#[test]
fn endpoint_identity_and_debug() {
    let zero = ZeroCode::<Gf1>::new(3);
    let full = FullCode::<Gf1>::new(3);
    assert_eq!(zero, ZeroCode::new(3));
    assert_ne!(zero, ZeroCode::new(4));
    assert_eq!(full, FullCode::new(3));
    assert_ne!(full, FullCode::new(2));
    let zero_debug = format!("{zero:?}");
    assert!(zero_debug.starts_with("ZeroCode"), "{zero_debug}");
    assert!(zero_debug.contains("length: 3"), "{zero_debug}");
    let full_debug = format!("{full:?}");
    assert!(full_debug.starts_with("FullCode"), "{full_debug}");
    assert!(full_debug.contains("length: 3"), "{full_debug}");

    Syndrome::syndrome_workspace(&zero).expect("infallible");
    Syndrome::syndrome_workspace(&full).expect("infallible");
    assert_eq!(Encoder::code(&zero), &zero);
    assert_eq!(Encoder::code(&full), &full);
}

/// A closure over a dimension-bearing family forwards the family's
/// dimension, compares variant-wise, and clones into an equal value.
#[test]
fn closure_forwards_dimension_equality_and_debug() {
    type Family = FullCode<Gf1>;
    let family: Closure<Family> = Closure::Family(FullCode::new(3));
    let zero: Closure<Family> = Closure::Zero(ZeroCode::new(3));
    let full: Closure<Family> = Closure::Full(FullCode::new(3));
    assert_eq!(family.dimension(), 3);
    assert_eq!(zero.dimension(), 0);
    assert_eq!(full.dimension(), 3);

    for closure in [&family, &zero, &full] {
        assert_eq!(&closure.clone(), closure);
    }
    assert_ne!(family, full, "same span, different variant");
    assert_ne!(zero, Closure::Zero(ZeroCode::new(2)));
    assert!(format!("{family:?}").starts_with("Family(FullCode"));
    assert!(format!("{zero:?}").starts_with("Zero(ZeroCode"));
    assert!(format!("{full:?}").starts_with("Full(FullCode"));

    let mut trivial = Syndrome::syndrome_workspace(&full).expect("endpoint prepares");
    assert!(matches!(trivial, FamilyWorkspace::Trivial));
    full.syndrome_into(&[e(1); 3], &mut [], &mut trivial)
        .expect("infallible");
    let mut family_ws = Syndrome::syndrome_workspace(&family).expect("family prepares");
    assert!(matches!(family_ws, FamilyWorkspace::Family(())));
    family
        .syndrome_into(&[e(1); 3], &mut [], &mut family_ws)
        .expect("infallible");
}

#[test]
#[should_panic(expected = "full closure variant was prepared with a family workspace")]
fn closure_full_membership_with_family_workspace_panics() {
    let full: Closure<ToyParity> = Closure::Full(FullCode::new(3));
    let _ = full.contains(&[e(0); 3], &mut FamilyWorkspace::Family(()));
}

#[test]
#[should_panic(expected = "family closure variant was prepared with a trivial workspace")]
fn closure_family_syndrome_with_trivial_workspace_panics() {
    let family = Closure::Family(ToyParity);
    let mut out = [e(0); 2];
    let _ = family.syndrome_into(&[e(0); 3], &mut out, &mut FamilyWorkspace::Trivial);
}

#[test]
#[should_panic(expected = "zero closure variant was prepared with a family workspace")]
fn closure_zero_syndrome_with_family_workspace_panics() {
    let zero: Closure<ToyParity> = Closure::Zero(ZeroCode::new(3));
    let mut out = [e(0); 3];
    let _ = zero.syndrome_into(&[e(0); 3], &mut out, &mut FamilyWorkspace::Family(()));
}

#[test]
#[should_panic(expected = "full closure variant was prepared with a family workspace")]
fn closure_full_syndrome_with_family_workspace_panics() {
    let full: Closure<ToyParity> = Closure::Full(FullCode::new(3));
    let _ = full.syndrome_into(&[e(0); 3], &mut [], &mut FamilyWorkspace::Family(()));
}

/// Wrong-length endpoint and coordinate-map buffers panic naming the
/// operation and the offending and expected sizes (the `A3` classification).
#[test]
fn endpoint_codes_reject_wrong_lengths() {
    let zero = ZeroCode::<Gf1>::new(3);
    let full = FullCode::<Gf1>::new(3);
    let z = Elem::<Gf1>::ZERO;
    assert_panics(vec![
        (
            "ZeroCode::syndrome_into: word has length 2, expected 3".to_owned(),
            Box::new(move || {
                let _ = zero.syndrome_into(&[z; 2], &mut [z; 3], &mut ());
            }),
        ),
        (
            "ZeroCode::syndrome_into: output has length 2, expected the check count 3".to_owned(),
            Box::new(move || {
                let _ = zero.syndrome_into(&[z; 3], &mut [z; 2], &mut ());
            }),
        ),
        (
            "ZeroCode::encode_into: the zero code has no message coordinates, got 1".to_owned(),
            Box::new(move || {
                let _ = zero.encode_into(&[z], &mut [z; 3], &mut ());
            }),
        ),
        (
            "ZeroCode::encode_into: output has length 4, expected the code length 3".to_owned(),
            Box::new(move || {
                let _ = zero.encode_into(&[], &mut [z; 4], &mut ());
            }),
        ),
        (
            "FullCode::contains: word has length 4, expected 3".to_owned(),
            Box::new(move || {
                let _ = full.contains(&[z; 4], &mut ());
            }),
        ),
        (
            "FullCode::syndrome_into: word has length 1, expected 3".to_owned(),
            Box::new(move || {
                let _ = full.syndrome_into(&[z], &mut [], &mut ());
            }),
        ),
        (
            "FullCode::syndrome_into: output has length 1, expected the empty check count"
                .to_owned(),
            Box::new(move || {
                let _ = full.syndrome_into(&[z; 3], &mut [z], &mut ());
            }),
        ),
        (
            "FullCode::encode_into: output has length 2, expected the code length 3".to_owned(),
            Box::new(move || {
                let _ = full.encode_into(&[z; 3], &mut [z; 2], &mut ());
            }),
        ),
    ]);
}

#[test]
fn coordinate_maps_reject_wrong_lengths() {
    let map = CoordinateMap::new(4, vec![0, 2]);
    let z = Elem::<Gf1>::ZERO;
    assert_panics(vec![
        (
            "CoordinateMap::gather_into: output has length 3, expected the new length 2".to_owned(),
            Box::new(|| map.gather_into(&[z; 4], &mut [z; 3])),
        ),
        (
            "CoordinateMap::scatter_into: source has length 3, expected the new length 2"
                .to_owned(),
            Box::new(|| map.scatter_into(&[z; 3], &mut [z; 4])),
        ),
        (
            "CoordinateMap::scatter_into: output has length 5, expected the old length 4"
                .to_owned(),
            Box::new(|| map.scatter_into(&[z; 2], &mut [z; 5])),
        ),
    ]);
}

#[test]
fn incremental_syndrome_endpoints_and_closure_match_full_syndrome() {
    let zero = ZeroCode::<Gf1>::new(3);
    let full = FullCode::<Gf1>::new(3);
    let mut syn = [e(0); 3];
    zero.update_syndrome_into(1, e(1), &mut syn, &mut ())
        .expect("infallible");
    zero.update_syndrome_into(2, e(0), &mut syn, &mut ())
        .expect("infallible");
    assert_eq!(syn, [e(0), e(1), e(0)]);
    full.update_syndrome_into(2, e(1), &mut [], &mut ())
        .expect("infallible");

    let family = Closure::Family(ToyParity);
    let mut family_ws = Syndrome::syndrome_workspace(&family).expect("prepares");
    let mut fsyn = [e(0); 2];
    family
        .update_syndrome_into(0, e(1), &mut fsyn, &mut family_ws)
        .expect("infallible");
    family
        .update_syndrome_into(1, e(1), &mut fsyn, &mut family_ws)
        .expect("infallible");
    let mut expected = [e(0); 2];
    family
        .syndrome_into(&[e(1), e(1), e(0)], &mut expected, &mut family_ws)
        .expect("infallible");
    assert_eq!(fsyn, expected);

    let cz: Closure<ToyParity> = Closure::Zero(zero);
    let cf: Closure<ToyParity> = Closure::Full(full);
    let mut trivial = Syndrome::syndrome_workspace(&cz).expect("prepares");
    let mut zsyn = [e(0); 3];
    cz.update_syndrome_into(2, e(1), &mut zsyn, &mut trivial)
        .expect("infallible");
    assert_eq!(zsyn, [e(0), e(0), e(1)]);
    cf.update_syndrome_into(0, e(1), &mut [], &mut trivial)
        .expect("infallible");

    assert_panics(vec![
        (
            "ZeroCode::update_syndrome_into: coordinate 3 is out of range for length 3".to_owned(),
            Box::new(move || {
                let _ = zero.update_syndrome_into(3, e(1), &mut [e(0); 3], &mut ());
            }),
        ),
        (
            "ZeroCode::update_syndrome_into: syndrome has length 2, expected the check count 3"
                .to_owned(),
            Box::new(move || {
                let _ = zero.update_syndrome_into(0, e(1), &mut [e(0); 2], &mut ());
            }),
        ),
        (
            "FullCode::update_syndrome_into: coordinate 3 is out of range for length 3".to_owned(),
            Box::new(move || {
                let _ = full.update_syndrome_into(3, e(1), &mut [], &mut ());
            }),
        ),
        (
            "FullCode::update_syndrome_into: syndrome has length 1, expected the empty check count"
                .to_owned(),
            Box::new(move || {
                let _ = full.update_syndrome_into(0, e(1), &mut [e(0)], &mut ());
            }),
        ),
        (
            "family closure variant was prepared with a trivial workspace".to_owned(),
            Box::new(move || {
                let _ = family.update_syndrome_into(
                    0,
                    e(1),
                    &mut [e(0); 2],
                    &mut FamilyWorkspace::Trivial,
                );
            }),
        ),
        (
            "zero closure variant was prepared with a family workspace".to_owned(),
            Box::new(move || {
                let _ = cz.update_syndrome_into(
                    0,
                    e(1),
                    &mut [e(0); 3],
                    &mut FamilyWorkspace::Family(()),
                );
            }),
        ),
        (
            "full closure variant was prepared with a family workspace".to_owned(),
            Box::new(move || {
                let _ = cf.update_syndrome_into(0, e(1), &mut [], &mut FamilyWorkspace::Family(()));
            }),
        ),
    ]);
}
