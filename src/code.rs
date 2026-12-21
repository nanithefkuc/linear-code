//! Capability interfaces for linear codes, the canonical [`Gf1`] binary field
//! alias, and the matrix-free endpoint states.
//!
//! A linear code is a subspace `C` of `F^n`. The capabilities are deliberately
//! separate: describing a code, knowing its exact dimension, answering
//! membership queries, producing syndromes, and encoding messages are
//! different jobs, and a downstream implementation supplies only what its
//! representation genuinely supports. A sparse-check consumer can answer
//! membership without ever computing a rank; a check-only description need
//! not materialize a generator to exist.
//!
//! | Capability | Supplies | Does not require |
//! | --- | --- | --- |
//! | [`Code`] | Associated `Field`; coordinate length | Dimension, cardinality, matrices, generators |
//! | [`Dimension`] | Exact dimension | Implicit rank calculation during membership |
//! | [`Membership`] | Reusable workspace; fallible `contains` | Syndrome materialization, encoder, decoder |
//! | [`Syndrome`] | Stored check count; fallible `syndrome_into` | Check independence or dimension knowledge |
//! | [`IncrementalSyndrome`] | In-place syndrome update for a single-coordinate delta | Full-word recomputation, dimension knowledge |
//! | [`Encoder`] | A message basis plan referring to a [`Dimension`] code | A universal message basis for the underlying subspace |
//!
//! All capability traits are intentionally unsealed: family codecs and
//! sparse consumers implement them directly. New traits must never require
//! types from a Layer-4 codec crate.
//!
//! # Workspaces
//!
//! Each fallible capability prepares an associated workspace. Workspaces own
//! capacity and temporary state and may cache an immutable query plan keyed by
//! stable source identity. Geometry-compatible workspaces are reusable across
//! plans of the same type and field; stale plans are replaced before use.
//! Implementations that need no state use `()`.
//! There is deliberately no default `contains` that allocates an n-entry
//! buffer.
//!
//! # Endpoints
//!
//! [`ZeroCode`], [`FullCode`], and length zero are ordinary states, provided
//! as explicit trivial descriptions rather than as decompositions of empty
//! matrices. They supply structure and encoding, not brute-force runtime
//! decoders. [`Closure`] collects a family code together with the two
//! endpoint states as one result type.

use core::convert::Infallible;
use core::fmt;
use core::marker::PhantomData;

use fgf::{Elem, Field, FieldElem, FiniteField, binary::Polynomial};

/// The canonical degree-one `fgf` binary field: `GF(2^1)` as `GF(2)[x]/(x+1)`.
///
/// Follows `fgf`'s binary-degree naming convention and matches the presentation
/// returned by [`fgf::ops::bits::dot_product`], so binary codecs and
/// bit-packed binary representations share one field type without requiring
/// the `matrix` feature.
pub type Gf1 = FiniteField<2, 1, Polynomial<3>>;

/// One scalar of the field presentation behind a code: an abbreviation for
/// `fgf::Elem<<C as Code>::Field>`.
///
/// Expands directly to the associated field element without an additional
/// storage-size requirement on the code description.
pub type Symbol<C> = Elem<<C as Code>::Field>;

/// A linear code: a subspace of `F^n`, described by whatever information its
/// owner retains.
///
/// The dominant presentation convention is the row generator (`G` rows span
/// the code; messages are row vectors), but the trait records only the
/// ambient geometry: the field and the coordinate count. Dimension,
/// membership, checking, and encoding are separate capabilities.
pub trait Code {
    /// The finite field the code lives over. The presentation is part of the
    /// type: two presentations of the same order are not interchangeable
    /// without an explicit [`fgf::maps`] conversion.
    type Field: Field;

    /// The number of coordinates `n`. Supports every `n >= 0`, including
    /// the length-zero code.
    fn length(&self) -> usize;
}

/// A code whose exact dimension is known.
///
/// Implementations report a validated or computed dimension; nothing here
/// permits an expensive implicit rank calculation during membership.
pub trait Dimension: Code {
    /// The exact dimension `k` of the subspace, `0 <= k <= n`.
    fn dimension(&self) -> usize;
}

/// Fallible membership testing against a caller-prepared workspace.
pub trait Membership: Code {
    /// Prepared temporary state, owned by the caller and reusable across
    /// compatible geometries.
    type Workspace;

    /// The implementation's associated error, typically forwarded capacity
    /// or preparation failures from lower algebra.
    type Error;

    /// Prepares (or re-prepares) a workspace for this code's geometry.
    ///
    /// # Errors
    ///
    /// Returns the associated error when the representable geometry cannot
    /// be reserved through a fallible lower API. An implementation whose
    /// preparation cannot fail still exposes the fallible shape, returning
    /// [`Infallible`] as its error.
    fn membership_workspace(&self) -> Result<Self::Workspace, Self::Error>;

    /// Reports whether `word` lies in the code.
    ///
    /// Wrong word length is structural misuse and panics with context.
    ///
    /// # Errors
    ///
    /// Propagates the workspace error when execution hits a fallible lower
    /// operation.
    ///
    /// # Panics
    ///
    /// Panics when `word.len()` differs from [`Code::length`], or when the
    /// workspace geometry is incompatible with this code.
    fn contains(
        &self,
        word: &[Symbol<Self>],
        workspace: &mut Self::Workspace,
    ) -> Result<bool, Self::Error>;
}

/// Fallible syndrome materialization against a caller-prepared workspace.
///
/// The stored check count is a property of the presentation, not of the
/// codimension: a check matrix with redundant rows reports its supplied row
/// count, and syndrome entries follow the supplied check order.
pub trait Syndrome: Code {
    /// Prepared temporary state, owned by the caller and reusable across
    /// compatible geometries.
    type Workspace;

    /// The implementation's associated error.
    type Error;

    /// The number of stored checks. This is not necessarily `n - k`.
    fn check_count(&self) -> usize;

    /// Prepares (or re-prepares) a workspace for this code's geometry.
    ///
    /// # Errors
    ///
    /// Returns the associated error when the representable geometry cannot
    /// be reserved through a fallible lower API.
    fn syndrome_workspace(&self) -> Result<Self::Workspace, Self::Error>;

    /// Writes the syndrome `H·wordᵀ` into `out`, in the presentation's
    /// stored check order.
    ///
    /// # Errors
    ///
    /// Propagates the workspace error when execution hits a fallible lower
    /// operation.
    ///
    /// # Panics
    ///
    /// Panics when `word.len()` differs from [`Code::length`], when
    /// `out.len()` differs from [`Syndrome::check_count`], or when the
    /// workspace geometry is incompatible with this code.
    fn syndrome_into(
        &self,
        word: &[Symbol<Self>],
        out: &mut [Symbol<Self>],
        workspace: &mut Self::Workspace,
    ) -> Result<(), Self::Error>;
}

/// Optional additive capability for updating an existing syndrome after a
/// single-coordinate perturbation.
///
/// By linearity of `H·wordᵀ`, replacing `word[coordinate]` by
/// `word[coordinate] + delta` shifts the syndrome by `delta · H[:, coordinate]`.
/// Implementations reuse [`Syndrome`]'s prepared workspace and error types and
/// are intentionally unsealed.
pub trait IncrementalSyndrome: Syndrome {
    /// Updates `syndrome` in place for a perturbation `delta` at `coordinate`:
    /// `syndrome += delta · H[:, coordinate]`.
    ///
    /// A zero `delta` leaves `syndrome` unchanged. Applying a sequence of
    /// `(coordinate, delta)` updates to a zero syndrome matches calling
    /// [`Syndrome::syndrome_into`] on the summed word.
    ///
    /// # Errors
    ///
    /// Propagates the workspace error when execution hits a fallible lower
    /// operation.
    ///
    /// # Panics
    ///
    /// Panics when `coordinate >= self.length()`, when `syndrome.len()`
    /// differs from [`Syndrome::check_count`], or when the workspace geometry
    /// is incompatible with this code.
    fn update_syndrome_into(
        &self,
        coordinate: usize,
        delta: Symbol<Self>,
        syndrome: &mut [Symbol<Self>],
        workspace: &mut Self::Workspace,
    ) -> Result<(), Self::Error>;
}

/// An encoding plan: a chosen message basis referring to one code.
///
/// Keep the code description separate from the encoder plan. Distinct plans
/// can describe the same code while assigning different codewords to the
/// same message; a plan therefore carries its own accessor and workspace,
/// and constructing a code never fixes a plan as a side effect.
pub trait Encoder {
    /// The code this plan encodes into. Its dimension gives the message
    /// length.
    type Code: Dimension;

    /// Prepared temporary state, owned by the caller.
    type Workspace;

    /// The implementation's associated error.
    type Error;

    /// The code this plan refers to.
    fn code(&self) -> &Self::Code;

    /// Prepares (or re-prepares) a workspace for this plan's geometry.
    ///
    /// # Errors
    ///
    /// Returns the associated error when the representable geometry cannot
    /// be reserved through a fallible lower API.
    fn encoder_workspace(&self) -> Result<Self::Workspace, Self::Error>;

    /// Encodes `message` into the codeword written to `out`.
    ///
    /// `message.len()` must equal the code dimension and `out.len()` the
    /// code length; violations are structural misuse. On any error `out`
    /// keeps its prior contents.
    ///
    /// # Errors
    ///
    /// Propagates the workspace error when execution hits a fallible lower
    /// operation.
    ///
    /// # Panics
    ///
    /// Panics on wrong message or output length, or on incompatible
    /// workspace geometry.
    fn encode_into(
        &self,
        message: &[Symbol<Self::Code>],
        out: &mut [Symbol<Self::Code>],
        workspace: &mut Self::Workspace,
    ) -> Result<(), Self::Error>;
}

// ---------------------------------------------------------------------------
// Endpoint states
// ---------------------------------------------------------------------------

/// The zero code `{0}` of a given length, including length zero.
///
/// An explicit trivial state: membership tests the zero word, the syndrome
/// presentation is the identity (every coordinate is an independent check),
/// and the only message is empty. Constructing it never decomposes an empty
/// matrix.
#[derive(Clone, Copy)]
pub struct ZeroCode<F: Field> {
    length: usize,
    field: PhantomData<F>,
}

impl<F: Field> fmt::Debug for ZeroCode<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ZeroCode")
            .field("length", &self.length)
            .field("field", &F::NAME)
            .finish()
    }
}

impl<F: Field> PartialEq for ZeroCode<F> {
    fn eq(&self, other: &Self) -> bool {
        self.length == other.length
    }
}

impl<F: Field> Eq for ZeroCode<F> {}

impl<F: Field> ZeroCode<F> {
    /// The zero code of the given length. Every `usize` length is valid,
    /// including zero.
    #[must_use]
    pub const fn new(length: usize) -> Self {
        Self {
            length,
            field: PhantomData,
        }
    }
}

impl<F: Field> Code for ZeroCode<F> {
    type Field = F;

    fn length(&self) -> usize {
        self.length
    }
}

impl<F: Field> Dimension for ZeroCode<F> {
    fn dimension(&self) -> usize {
        0
    }
}

impl<F: Field> Membership for ZeroCode<F> {
    type Workspace = ();
    type Error = Infallible;

    fn membership_workspace(&self) -> Result<(), Infallible> {
        Ok(())
    }

    fn contains(&self, word: &[Elem<F>], _workspace: &mut ()) -> Result<bool, Infallible> {
        assert_eq!(
            word.len(),
            self.length,
            "ZeroCode::contains: word has length {}, expected {}",
            word.len(),
            self.length
        );
        Ok(word.iter().all(|element| element.is_zero()))
    }
}

impl<F: Field> Syndrome for ZeroCode<F> {
    type Workspace = ();
    type Error = Infallible;

    fn check_count(&self) -> usize {
        // The identity check presentation: every coordinate is a check.
        self.length
    }

    fn syndrome_workspace(&self) -> Result<(), Infallible> {
        Ok(())
    }

    fn syndrome_into(
        &self,
        word: &[Elem<F>],
        out: &mut [Elem<F>],
        _workspace: &mut (),
    ) -> Result<(), Infallible> {
        assert_eq!(
            word.len(),
            self.length,
            "ZeroCode::syndrome_into: word has length {}, expected {}",
            word.len(),
            self.length
        );
        assert_eq!(
            out.len(),
            self.check_count(),
            "ZeroCode::syndrome_into: output has length {}, expected the check count {}",
            out.len(),
            self.check_count()
        );
        out.copy_from_slice(word);
        Ok(())
    }
}

impl<F: Field> IncrementalSyndrome for ZeroCode<F> {
    fn update_syndrome_into(
        &self,
        coordinate: usize,
        delta: Elem<F>,
        syndrome: &mut [Elem<F>],
        _workspace: &mut (),
    ) -> Result<(), Infallible> {
        assert!(
            coordinate < self.length,
            "ZeroCode::update_syndrome_into: coordinate {coordinate} is out of range for length {}",
            self.length
        );
        assert_eq!(
            syndrome.len(),
            self.check_count(),
            "ZeroCode::update_syndrome_into: syndrome has length {}, expected the check count {}",
            syndrome.len(),
            self.check_count()
        );
        syndrome[coordinate] = syndrome[coordinate].add(delta);
        Ok(())
    }
}

impl<F: Field> Encoder for ZeroCode<F> {
    type Code = ZeroCode<F>;
    type Workspace = ();
    type Error = Infallible;

    fn code(&self) -> &Self::Code {
        self
    }

    fn encoder_workspace(&self) -> Result<(), Infallible> {
        Ok(())
    }

    fn encode_into(
        &self,
        message: &[Elem<F>],
        out: &mut [Elem<F>],
        _workspace: &mut (),
    ) -> Result<(), Infallible> {
        assert_eq!(
            message.len(),
            0,
            "ZeroCode::encode_into: the zero code has no message coordinates, got {}",
            message.len()
        );
        assert_eq!(
            out.len(),
            self.length,
            "ZeroCode::encode_into: output has length {}, expected the code length {}",
            out.len(),
            self.length
        );
        out.fill(Elem::<F>::ZERO);
        Ok(())
    }
}

/// The full ambient space `F^n` of a given length, including length zero.
///
/// An explicit trivial state: every word is a codeword, the check
/// presentation is empty, and encoding copies the message. Constructing it
/// never decomposes an empty matrix.
#[derive(Clone, Copy)]
pub struct FullCode<F: Field> {
    length: usize,
    field: PhantomData<F>,
}

impl<F: Field> fmt::Debug for FullCode<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FullCode")
            .field("length", &self.length)
            .field("field", &F::NAME)
            .finish()
    }
}

impl<F: Field> PartialEq for FullCode<F> {
    fn eq(&self, other: &Self) -> bool {
        self.length == other.length
    }
}

impl<F: Field> Eq for FullCode<F> {}

impl<F: Field> FullCode<F> {
    /// The full space of the given length. Every `usize` length is valid,
    /// including zero.
    #[must_use]
    pub const fn new(length: usize) -> Self {
        Self {
            length,
            field: PhantomData,
        }
    }
}

impl<F: Field> Code for FullCode<F> {
    type Field = F;

    fn length(&self) -> usize {
        self.length
    }
}

impl<F: Field> Dimension for FullCode<F> {
    fn dimension(&self) -> usize {
        self.length
    }
}

impl<F: Field> Membership for FullCode<F> {
    type Workspace = ();
    type Error = Infallible;

    fn membership_workspace(&self) -> Result<(), Infallible> {
        Ok(())
    }

    fn contains(&self, word: &[Elem<F>], _workspace: &mut ()) -> Result<bool, Infallible> {
        assert_eq!(
            word.len(),
            self.length,
            "FullCode::contains: word has length {}, expected {}",
            word.len(),
            self.length
        );
        Ok(true)
    }
}

impl<F: Field> Syndrome for FullCode<F> {
    type Workspace = ();
    type Error = Infallible;

    fn check_count(&self) -> usize {
        0
    }

    fn syndrome_workspace(&self) -> Result<(), Infallible> {
        Ok(())
    }

    fn syndrome_into(
        &self,
        word: &[Elem<F>],
        out: &mut [Elem<F>],
        _workspace: &mut (),
    ) -> Result<(), Infallible> {
        assert_eq!(
            word.len(),
            self.length,
            "FullCode::syndrome_into: word has length {}, expected {}",
            word.len(),
            self.length
        );
        assert!(
            out.is_empty(),
            "FullCode::syndrome_into: output has length {}, expected the empty check count",
            out.len()
        );
        Ok(())
    }
}

impl<F: Field> IncrementalSyndrome for FullCode<F> {
    fn update_syndrome_into(
        &self,
        coordinate: usize,
        _delta: Elem<F>,
        syndrome: &mut [Elem<F>],
        _workspace: &mut (),
    ) -> Result<(), Infallible> {
        assert!(
            coordinate < self.length,
            "FullCode::update_syndrome_into: coordinate {coordinate} is out of range for length {}",
            self.length
        );
        assert!(
            syndrome.is_empty(),
            "FullCode::update_syndrome_into: syndrome has length {}, expected the empty check count",
            syndrome.len()
        );
        Ok(())
    }
}

impl<F: Field> Encoder for FullCode<F> {
    type Code = FullCode<F>;
    type Workspace = ();
    type Error = Infallible;

    fn code(&self) -> &Self::Code {
        self
    }

    fn encoder_workspace(&self) -> Result<(), Infallible> {
        Ok(())
    }

    fn encode_into(
        &self,
        message: &[Elem<F>],
        out: &mut [Elem<F>],
        _workspace: &mut (),
    ) -> Result<(), Infallible> {
        assert_eq!(
            message.len(),
            self.length,
            "FullCode::encode_into: message has length {}, expected the code dimension {}",
            message.len(),
            self.length
        );
        assert_eq!(
            out.len(),
            self.length,
            "FullCode::encode_into: output has length {}, expected the code length {}",
            out.len(),
            self.length
        );
        out.copy_from_slice(message);
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Closure over family and endpoint states
// ---------------------------------------------------------------------------

/// Prepared-workspace state for a [`Closure`]: either the family member's
/// own workspace or the trivial state of an endpoint variant.
///
/// One wrapper serves both the [`Membership`] and [`Syndrome`] instantiations
/// at their respective associated workspace types.
#[derive(Clone, Debug)]
pub enum FamilyWorkspace<W> {
    /// The family member prepared its own workspace.
    Family(W),
    /// An endpoint variant needs no prepared state.
    Trivial,
}

/// A code position that resolves to a family member, the zero code, or the
/// full space over the family's field.
///
/// Operations whose results land on an endpoint return the corresponding
/// variant, so callers receive the actual zero/full-space state instead of a
/// degenerate matrix-backed description. The variants are expected to agree
/// on length; a hand-built inconsistent closure surfaces mismatches as
/// operand panics from the delegated operations.
///
/// Capabilities transfer conditionally: [`Code`] always; [`Dimension`] when
/// the family member has one; [`Membership`] and [`Syndrome`] when the family
/// member has them, through [`FamilyWorkspace`]. Encoding stays with the
/// family member's own plans. Nothing here forces a matrix-backed family.
pub enum Closure<C: Code> {
    /// A family code supplied by its owning crate.
    Family(C),
    /// The zero endpoint over the family field.
    Zero(ZeroCode<C::Field>),
    /// The full-space endpoint over the family field.
    Full(FullCode<C::Field>),
}

impl<C: Code + Clone> Clone for Closure<C> {
    fn clone(&self) -> Self {
        match self {
            Self::Family(code) => Self::Family(code.clone()),
            Self::Zero(zero) => Self::Zero(*zero),
            Self::Full(full) => Self::Full(*full),
        }
    }
}

impl<C: Code + fmt::Debug> fmt::Debug for Closure<C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Family(code) => f.debug_tuple("Family").field(code).finish(),
            Self::Zero(zero) => f.debug_tuple("Zero").field(zero).finish(),
            Self::Full(full) => f.debug_tuple("Full").field(full).finish(),
        }
    }
}

impl<C: Code + PartialEq> PartialEq for Closure<C> {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Family(a), Self::Family(b)) => a == b,
            (Self::Zero(a), Self::Zero(b)) => a == b,
            (Self::Full(a), Self::Full(b)) => a == b,
            _ => false,
        }
    }
}

impl<C: Code + Eq> Eq for Closure<C> {}

impl<C: Code> Code for Closure<C> {
    type Field = C::Field;

    fn length(&self) -> usize {
        match self {
            Self::Family(code) => code.length(),
            Self::Zero(zero) => zero.length(),
            Self::Full(full) => full.length(),
        }
    }
}

impl<C: Dimension> Dimension for Closure<C> {
    fn dimension(&self) -> usize {
        match self {
            Self::Family(code) => code.dimension(),
            Self::Zero(zero) => zero.dimension(),
            Self::Full(full) => full.dimension(),
        }
    }
}

impl<C: Membership> Membership for Closure<C> {
    type Workspace = FamilyWorkspace<<C as Membership>::Workspace>;
    type Error = <C as Membership>::Error;

    fn membership_workspace(&self) -> Result<Self::Workspace, Self::Error> {
        match self {
            Self::Family(code) => code.membership_workspace().map(FamilyWorkspace::Family),
            Self::Zero(_) | Self::Full(_) => Ok(FamilyWorkspace::Trivial),
        }
    }

    fn contains(
        &self,
        word: &[Symbol<Self>],
        workspace: &mut Self::Workspace,
    ) -> Result<bool, Self::Error> {
        match self {
            Self::Family(code) => match workspace {
                FamilyWorkspace::Family(inner) => code.contains(word, inner),
                FamilyWorkspace::Trivial => {
                    mismatched_workspace("Closure::contains", closure_variant(self), "trivial")
                }
            },
            Self::Zero(zero) => match workspace {
                FamilyWorkspace::Trivial => {
                    zero.contains(word, &mut ()).map_err(|never| match never {})
                }
                FamilyWorkspace::Family(_) => {
                    mismatched_workspace("Closure::contains", closure_variant(self), "family")
                }
            },
            Self::Full(full) => match workspace {
                FamilyWorkspace::Trivial => {
                    full.contains(word, &mut ()).map_err(|never| match never {})
                }
                FamilyWorkspace::Family(_) => {
                    mismatched_workspace("Closure::contains", closure_variant(self), "family")
                }
            },
        }
    }
}

impl<C: Syndrome> Syndrome for Closure<C> {
    type Workspace = FamilyWorkspace<<C as Syndrome>::Workspace>;
    type Error = <C as Syndrome>::Error;

    fn check_count(&self) -> usize {
        match self {
            Self::Family(code) => code.check_count(),
            Self::Zero(zero) => zero.check_count(),
            Self::Full(full) => full.check_count(),
        }
    }

    fn syndrome_workspace(&self) -> Result<Self::Workspace, Self::Error> {
        match self {
            Self::Family(code) => code.syndrome_workspace().map(FamilyWorkspace::Family),
            Self::Zero(_) | Self::Full(_) => Ok(FamilyWorkspace::Trivial),
        }
    }

    fn syndrome_into(
        &self,
        word: &[Symbol<Self>],
        out: &mut [Symbol<Self>],
        workspace: &mut Self::Workspace,
    ) -> Result<(), Self::Error> {
        match self {
            Self::Family(code) => match workspace {
                FamilyWorkspace::Family(inner) => code.syndrome_into(word, out, inner),
                FamilyWorkspace::Trivial => {
                    mismatched_workspace("Closure::syndrome_into", closure_variant(self), "trivial")
                }
            },
            Self::Zero(zero) => match workspace {
                FamilyWorkspace::Trivial => zero
                    .syndrome_into(word, out, &mut ())
                    .map_err(|never| match never {}),
                FamilyWorkspace::Family(_) => {
                    mismatched_workspace("Closure::syndrome_into", closure_variant(self), "family")
                }
            },
            Self::Full(full) => match workspace {
                FamilyWorkspace::Trivial => full
                    .syndrome_into(word, out, &mut ())
                    .map_err(|never| match never {}),
                FamilyWorkspace::Family(_) => {
                    mismatched_workspace("Closure::syndrome_into", closure_variant(self), "family")
                }
            },
        }
    }
}

impl<C: IncrementalSyndrome> IncrementalSyndrome for Closure<C> {
    fn update_syndrome_into(
        &self,
        coordinate: usize,
        delta: Symbol<Self>,
        syndrome: &mut [Symbol<Self>],
        workspace: &mut Self::Workspace,
    ) -> Result<(), Self::Error> {
        match self {
            Self::Family(code) => match workspace {
                FamilyWorkspace::Family(inner) => {
                    code.update_syndrome_into(coordinate, delta, syndrome, inner)
                }
                FamilyWorkspace::Trivial => mismatched_workspace(
                    "Closure::update_syndrome_into",
                    closure_variant(self),
                    "trivial",
                ),
            },
            Self::Zero(zero) => match workspace {
                FamilyWorkspace::Trivial => zero
                    .update_syndrome_into(coordinate, delta, syndrome, &mut ())
                    .map_err(|never| match never {}),
                FamilyWorkspace::Family(_) => mismatched_workspace(
                    "Closure::update_syndrome_into",
                    closure_variant(self),
                    "family",
                ),
            },
            Self::Full(full) => match workspace {
                FamilyWorkspace::Trivial => full
                    .update_syndrome_into(coordinate, delta, syndrome, &mut ())
                    .map_err(|never| match never {}),
                FamilyWorkspace::Family(_) => mismatched_workspace(
                    "Closure::update_syndrome_into",
                    closure_variant(self),
                    "family",
                ),
            },
        }
    }
}

/// Builds the structural-misuse panic for a workspace/code variant mismatch.
///
/// A wrong prepared-workspace variant is API misuse, not a data condition:
/// it panics naming the operation and both offending variants. The helper
/// returns the never type so call sites stay expression-shaped.
#[cold]
fn mismatched_workspace(operation: &str, closure: &str, workspace: &str) -> ! {
    panic!("{operation}: {closure} closure variant was prepared with a {workspace} workspace")
}

const fn closure_variant<C: Code>(closure: &Closure<C>) -> &'static str {
    match closure {
        Closure::Family(_) => "family",
        Closure::Zero(_) => "zero",
        Closure::Full(_) => "full",
    }
}
