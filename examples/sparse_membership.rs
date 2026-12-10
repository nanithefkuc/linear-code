//! Sparse consumer proof: checking word membership needs neither an exact
//! dimension nor a matrix.
//!
//! This example defines a toy LDPC-style code purely as sparse check
//! equations over GF(3) and implements only [`Code`] and [`Membership`] for
//! it — no `Dimension`, no `Syndrome`, no `Encoder`, no `gfm`, and no dense
//! or bit-packed representation anywhere. It compiles and runs even with
//! `--no-default-features` (the `matrix` feature off), which is the whole
//! point: the capability split lets a sparse consumer answer membership
//! queries with prepared workspace state while the heavier capabilities stay
//! optional.
//!
//! Run with `cargo run --example sparse_membership`.

use core::convert::Infallible;

use fgf::{Elem, FiniteField};
use linear_code::code::{Closure, Code, Membership, ZeroCode};

type Gf3 = FiniteField<3, 1>;

/// A length-6 code over GF(3) defined by three sparse check equations:
///
/// - `c0 + c1 + c2 = 0`
/// - `c3 + c4 + c5 = 0`
/// - `c0 + 2·c3 = 0`
///
/// Each check is stored as its support: `(coordinate, coefficient)` pairs.
/// The solutions form a two-parameter family, but nothing else about the
/// code is known or computed here — no rank, no basis, no matrices.
#[derive(Clone)]
struct SparseCheckCode {
    length: usize,
    checks: Vec<Vec<(usize, Elem<Gf3>)>>,
}

impl Code for SparseCheckCode {
    type Field = Gf3;

    fn length(&self) -> usize {
        self.length
    }
}

impl Membership for SparseCheckCode {
    // The query itself needs no temporary state: each equation accumulates
    // directly. Implementations that need scratch own a richer workspace.
    type Workspace = ();
    type Error = Infallible;

    fn membership_workspace(&self) -> Result<(), Infallible> {
        Ok(())
    }

    fn contains(&self, word: &[Elem<Gf3>], _workspace: &mut ()) -> Result<bool, Infallible> {
        assert_eq!(
            word.len(),
            self.length,
            "SparseCheckCode::contains: word has length {}, expected {}",
            word.len(),
            self.length
        );
        Ok(self.checks.iter().all(|check| {
            let mut accumulator = Elem::<Gf3>::ZERO;
            for &(coordinate, coefficient) in check {
                accumulator = accumulator.add(coefficient.mul(word[coordinate]));
            }
            accumulator.is_zero()
        }))
    }
}

fn main() {
    let residue = |value: u64| Elem::<Gf3>::from_residue(value).expect("residue below 3");

    let code = SparseCheckCode {
        length: 6,
        checks: vec![
            vec![(0, residue(1)), (1, residue(1)), (2, residue(1))],
            vec![(3, residue(1)), (4, residue(1)), (5, residue(1))],
            vec![(0, residue(1)), (3, residue(2))],
        ],
    };

    // One workspace, prepared once, reused across every query below.
    code.membership_workspace().expect("trivial workspace");

    // A solution of all three equations: (1, 0, 2, 1, 1, 1), plus the zero
    // word.
    let codeword = [
        residue(1),
        residue(0),
        residue(2),
        residue(1),
        residue(1),
        residue(1),
    ];
    assert!(code.contains(&codeword, &mut ()).expect("infallible"));
    assert!(
        code.contains(&[Elem::<Gf3>::ZERO; 6], &mut ())
            .expect("infallible")
    );

    // A word violating the first equation (1 + 1 + 0 = 2 ≠ 0).
    let bad_first = [
        residue(1),
        residue(1),
        residue(0),
        residue(0),
        residue(0),
        residue(0),
    ];
    assert!(!code.contains(&bad_first, &mut ()).expect("infallible"));

    // A word satisfying the first two equations but violating the third
    // (1 + 2·0 = 1 ≠ 0).
    let bad_third = [
        residue(1),
        residue(0),
        residue(2),
        residue(0),
        residue(1),
        residue(2),
    ];
    assert!(!code.contains(&bad_third, &mut ()).expect("infallible"));

    // The endpoint states wrap around the same membership seam without any
    // matrix machinery: a closure position resolves to the family, the zero
    // code, or the full space over the family field.
    let family_closure = Closure::Family(code.clone());
    let mut family_workspace = family_closure
        .membership_workspace()
        .expect("family workspace prepares");
    assert!(
        family_closure
            .contains(&codeword, &mut family_workspace)
            .expect("infallible")
    );
    assert!(
        !family_closure
            .contains(&bad_first, &mut family_workspace)
            .expect("infallible")
    );

    let zero_closure: Closure<SparseCheckCode> = Closure::Zero(ZeroCode::new(6));
    let mut trivial = zero_closure
        .membership_workspace()
        .expect("endpoint workspace");
    assert!(
        zero_closure
            .contains(&[Elem::<Gf3>::ZERO; 6], &mut trivial)
            .expect("infallible")
    );
    assert!(
        !zero_closure
            .contains(&codeword, &mut trivial)
            .expect("infallible")
    );

    println!("sparse membership example: all assertions passed");
}
