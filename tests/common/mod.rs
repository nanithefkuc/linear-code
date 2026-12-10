//! Shared test fixtures and the bounded codeword oracle.
//!
//! Included by several test binaries (`mod common;`). Every enumeration
//! here is deliberately bounded to small fields and dimensions so each test
//! file completes in seconds; the oracle compares actual codeword sets,
//! never source text or incidental basis ordering.
//!
//! Not every binary uses every helper, hence the crate-style allow.
#![allow(dead_code)]

use fgf::binary::{AES, Polynomial};
use fgf::{Elem, FieldElem, FiniteField};
use linear_code::code::{Dimension, Encoder};
use linear_code::operations::CoordinateMap;

/// Hard cap on oracle message-space size: a test that exceeds it is a test
/// bug, not a slower machine's problem.
const ORACLE_CAP: usize = 100_000;

/// GF(2^8) under the AES polynomial, for the binary-extension axis.
pub type Gf256 = FiniteField<2, 8, Polynomial<AES>>;

/// The full element list of a small prime field GF(P), ascending by
/// residue. Bounded to the enumeration caps above.
pub fn prime_alphabet<const P: u64>() -> Vec<Elem<FiniteField<P, 1>>> {
    (0..P)
        .map(|value| {
            Elem::<FiniteField<P, 1>>::from_residue(value)
                .expect("residue below the characteristic")
        })
        .collect()
}

/// The full element list of [`Gf256`], by presentation index.
pub fn gf256_alphabet() -> Vec<Elem<Gf256>> {
    (0..256u128)
        .map(|index| Elem::from_index(index).expect("index below the field order"))
        .collect()
}

/// Enumerates the codeword set of an encoder plan: every message over the
/// supplied full-field alphabet, encoded and canonically ordered.
///
/// The oracle path (systematic transforms) is algebraically independent of
/// the membership/syndrome paths under test, so agreement is meaningful and
/// disagreement localizes.
pub fn enumerate_codewords<C, E>(
    encoder: &E,
    alphabet: &[Elem<C::Field>],
) -> Vec<Vec<Elem<C::Field>>>
where
    C: Dimension,
    E: Encoder<Code = C>,
    E::Error: core::fmt::Debug,
{
    let dimension = encoder.code().dimension();
    let length = encoder.code().length();

    let mut messages: Vec<Vec<Elem<C::Field>>> = vec![Vec::new()];
    for _ in 0..dimension {
        let mut next = Vec::with_capacity(messages.len() * alphabet.len());
        for prefix in &messages {
            for &element in alphabet {
                let mut candidate = prefix.clone();
                candidate.push(element);
                next.push(candidate);
            }
        }
        messages = next;
    }
    assert!(
        messages.len() <= ORACLE_CAP,
        "oracle cap exceeded: {} messages",
        messages.len()
    );

    let mut codewords = Vec::with_capacity(messages.len());
    let mut word = vec![Elem::<C::Field>::ZERO; length];
    let mut workspace = match encoder.encoder_workspace() {
        Ok(workspace) => workspace,
        Err(error) => panic!("encoder workspace preparation failed: {error:?}"),
    };
    for message in &messages {
        match encoder.encode_into(message, &mut word, &mut workspace) {
            Ok(()) => codewords.push(word.clone()),
            Err(error) => panic!("encoding failed: {error:?}"),
        }
    }
    canonical(codewords)
}

/// Every word of the given length over the alphabet — the ambient space,
/// for exhaustive containment agreements. Callers keep `q^n` tiny.
pub fn ambient_words<F: fgf::Field>(alphabet: &[Elem<F>], length: usize) -> Vec<Vec<Elem<F>>> {
    let mut words: Vec<Vec<Elem<F>>> = vec![Vec::new()];
    for _ in 0..length {
        let mut next = Vec::with_capacity(words.len() * alphabet.len());
        for prefix in &words {
            for &element in alphabet {
                let mut candidate = prefix.clone();
                candidate.push(element);
                next.push(candidate);
            }
        }
        words = next;
    }
    assert!(
        words.len() <= ORACLE_CAP,
        "ambient cap exceeded: {} words",
        words.len()
    );
    canonical(words)
}

/// Sorts and deduplicates for set comparison; `Elem` carries a deterministic
/// total order through its canonical storage.
pub fn canonical<T: Ord>(mut values: Vec<T>) -> Vec<T> {
    values.sort();
    values.dedup();
    values
}

/// Applies a coordinate map to every word (gather), canonically ordered —
/// the independent expectation for permutation and puncturing results.
pub fn transformed_words<F: fgf::Field>(
    map: &CoordinateMap,
    words: &[Vec<Elem<F>>],
) -> Vec<Vec<Elem<F>>> {
    let mut out = Vec::with_capacity(words.len());
    let mut gathered = vec![Elem::<F>::ZERO; map.new_length()];
    for word in words {
        map.gather_into(word, &mut gathered);
        out.push(gathered.clone());
    }
    canonical(out)
}

/// The independent shortening expectation from a parent codeword list: keep
/// exactly the words vanishing on the removed coordinates, projected away
/// from them. This recomputes the mathematics from the definition, not
/// through the crate's solver path.
pub fn shortened_words<F: fgf::Field>(
    removed: &[usize],
    old_length: usize,
    words: &[Vec<Elem<F>>],
) -> Vec<Vec<Elem<F>>> {
    let mut is_removed = vec![false; old_length];
    for &coordinate in removed {
        is_removed[coordinate] = true;
    }
    let retained: Vec<usize> = (0..old_length)
        .filter(|coordinate| !is_removed[*coordinate])
        .collect();
    let mut out = Vec::new();
    for word in words {
        assert_eq!(word.len(), old_length, "fixture word length");
        if removed.iter().all(|&coordinate| word[coordinate].is_zero()) {
            let mut projected = vec![Elem::<F>::ZERO; retained.len()];
            for (slot, &old) in projected.iter_mut().zip(&retained) {
                *slot = word[old];
            }
            out.push(projected);
        }
    }
    canonical(out)
}

/// Runs `f`, requires it to panic, and returns the rendered message.
pub fn panic_text(f: impl FnOnce()) -> String {
    let payload =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).expect_err("the call must panic");
    if let Some(text) = payload.downcast_ref::<String>() {
        text.clone()
    } else if let Some(text) = payload.downcast_ref::<&str>() {
        (*text).to_owned()
    } else {
        panic!("non-string panic payload")
    }
}

/// Asserts that every case panics with a message carrying its expected
/// text (`assert_eq!` wraps it between its prefix and the operand dump).
pub fn assert_panics(cases: Vec<(String, Box<dyn FnOnce() + '_>)>) {
    for (expected, call) in cases {
        let text = panic_text(call);
        assert!(
            text.contains(expected.as_str()),
            "expected panic `{expected}`, got `{text}`"
        );
    }
}
