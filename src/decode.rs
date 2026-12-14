//! Decoder calling conventions: what a decoding engine owes a code, and
//! what a code owes an engine.
//!
//! This module owns *interfaces*, not algorithms. It defines how a decoder
//! refers to its code, prepares reusable state, accepts unordered erasure
//! information, and reports outcomes — so family codecs and external
//! engines can implement them without reverse dependencies. No generic
//! runtime decoding algorithm lives in this crate; concrete decoders belong
//! to the codec or engine that owns the mathematics.
//!
//! Every decoder has `type Code: Code` — deliberately *not* `Dimension`: a
//! sparse peeling consumer may not know its exact rank. Each exposes
//! `code(&self)`, a fallible workspace preparation, and `&self` execution
//! with caller-owned mutable output and workspace. Reports are associated
//! owned values rather than borrows of the current call's scratch; no
//! `Copy` bound and no GAT is required anywhere.
//!
//! # Shared mutation and failure rules
//!
//! - Wrong lengths, malformed index sets (repeated or out-of-range erased
//!   coordinates), and incompatible prepared-workspace geometry are API
//!   misuse: they panic with operation context.
//! - Valid-shaped words with no recoverable answer return a data-dependent
//!   [`Err`]; insufficient survivors are not a buffer-shape
//!   panic.
//! - Output remains unchanged on failure: implementations compute into the
//!   workspace, validate, then commit to `out`.
//! - Coordinate ordering and the distinction between a codeword and a
//!   message are uniform across interfaces: `received` and `out` are always
//!   full typed words in code-coordinate order.
//! - Field presentation is enforced by types; two presentations of one field
//!   are never implicitly interchanged.
//!
//! # Planned additive surface (not yet exported)
//!
//! Two further interfaces are designed and owned here but stay unpublished
//! until realistic implementor/caller examples compile against them, per
//! the stable-major freeze gate. Adding them later is an additive change;
//! freezing a speculative signature first is not. No placeholder or fake
//! implementation will ship for either.
//!
//! **List decoding.** Candidates are delivered pairwise-distinct through
//! `&mut dyn FnMut(&[Symbol<Code>]) -> core::ops::ControlFlow<()>` — a
//! callback method would prevent trait-object use, so the method takes the
//! closure directly. The callback receives a temporary borrowed candidate
//! and cannot mutably access the decoder's active workspace; retaining a
//! candidate requires the caller to copy it. No `Vec<Vec<Elem<F>>>` and no
//! lending iterator is required. A `Complete` report means every codeword
//! in the implementation's declared search region or ball was delivered;
//! caller cancellation, resource-limited truncation, and failure remain
//! distinguishable. Scores, if present, are implementation-specific.
//!
//! **Soft decoding.** The observation type is a parameter,
//! `SoftDecoder<Observation: ?Sized>`, never a hard-coded LLR scalar or a
//! dense q-entry likelihood table, so `[i8]`, `[i16]`, `[f32]`, or a
//! borrowed lifetime-bearing likelihood view (`SoftDecoder<View<'obs, F>>`,
//! with `'obs` absent from `Code`, `Workspace`, `Report`, and `Error`) fit
//! without this crate depending on `softmetric` or owning another message
//! representation. Soft observations encode erasures natively, so
//! `decode_soft_into` omits any separate `erased` slice; required
//! observation geometry and symbol order are documented by the
//! implementation. On `Ok`, `decode_soft_into` writes the complete hard
//! decision into `&mut [Symbol<Self::Code>]` and returns
//! `SoftOutcome<Self::Report>` distinguishing `Verified` (satisfies all
//! advertised code constraints; convergence is not a bounded-distance
//! certificate) from `Tentative` (nonconverged hard decision written to
//! `out`). On `Err`, `out` is unchanged. Posterior and extrinsic
//! accessors stay inherent methods on concrete workspaces rather than
//! requirements on the common trait.

use crate::code::{Code, Symbol};

/// Hard-decision erasure recovery: reconstruct the full codeword from the
/// surviving symbols.
///
/// Surviving symbols are assumed correct — recovery is not a corruption
/// detector. Recoverability is code-dependent: insufficient or
/// rank-deficient observations return a data-dependent error rather than a
/// partial answer.
pub trait ErasureDecoder {
    /// The code being recovered for. Only [`Code`] is
    /// required, never an exact dimension.
    type Code: Code;

    /// Prepared temporary state, owned by the caller: normalization masks,
    /// sorted erasure lists, elimination scratch, and persistent
    /// erasure-derived data owned by the implementation's plans.
    type Workspace;

    /// The implementation's associated error: observation-dependent
    /// recovery failure plus any propagated lower-algebra capacity error.
    type Error;

    /// An owned outcome value describing what happened — for example how
    /// many positions were recovered or which verification ran. Never a
    /// borrow of the call's scratch.
    type Report;

    /// The code this decoder refers to.
    fn code(&self) -> &Self::Code;

    /// Prepares (or re-prepares) a workspace for this decoder's geometry.
    ///
    /// # Errors
    ///
    /// Returns the associated error when the representable geometry cannot
    /// be reserved through a fallible lower API.
    fn erasure_workspace(&self) -> Result<Self::Workspace, Self::Error>;

    /// Recovers the full codeword into `out`.
    ///
    /// `received` is a full typed word in code-coordinate order; values at
    /// erased positions are ignored. `erased` lists erased coordinates in
    /// any order; a valid set is normalized inside the workspace (sorting
    /// or masking). On `Ok`, `out` holds the reconstructed codeword — never
    /// an ambiguous mixture of message and parity — and the returned report
    /// describes the outcome. On `Err`, `out` keeps its prior contents.
    ///
    /// # Errors
    ///
    /// Returns the data-dependent recovery failure when the observations do
    /// not determine a codeword (too few survivors, or a rank-deficient
    /// observation pattern for this code), plus any propagated lower-level
    /// error.
    ///
    /// # Panics
    ///
    /// Panics when `received.len()` or `out.len()` differs from
    /// [`Code::length`], when an erased index is
    /// out of range, when an index repeats, or when the prepared workspace
    /// geometry is incompatible with this code.
    fn recover_into(
        &self,
        received: &[Symbol<Self::Code>],
        erased: &[usize],
        out: &mut [Symbol<Self::Code>],
        workspace: &mut Self::Workspace,
    ) -> Result<Self::Report, Self::Error>;
}

/// Bounded-distance unique decoding: correct a hard word to the nearest
/// codeword within the implementation's declared guarantee.
///
/// The trait does not promise that every linear code admits radius
/// `floor((n-k)/2)`; each implementation documents its actual decoding
/// radius or other guarantee, and for families with a proven bound (such as
/// MDS codes in their owning codec) success verifies distance under the
/// declared bound. No machine-readable bounded-distance extension is
/// required initially; add one only when a reliability-engine consumer
/// needs it.
pub trait UniqueDecoder {
    /// The code being decoded against. Only
    /// [`Code`] is required, never an exact dimension.
    type Code: Code;

    /// Prepared temporary state, owned by the caller.
    type Workspace;

    /// The implementation's associated error: a no-admissible-candidate
    /// outcome plus any propagated lower-algebra capacity error.
    type Error;

    /// An owned outcome value describing the decoding result. Never a
    /// borrow of the call's scratch.
    type Report;

    /// The code this decoder refers to.
    fn code(&self) -> &Self::Code;

    /// Prepares (or re-prepares) a workspace for this decoder's geometry.
    ///
    /// # Errors
    ///
    /// Returns the associated error when the representable geometry cannot
    /// be reserved through a fallible lower API.
    fn decode_workspace(&self) -> Result<Self::Workspace, Self::Error>;

    /// Decodes `received` into `out`.
    ///
    /// `received` is a full typed hard word in code-coordinate order, and
    /// `erased` follows the same unordered convention as
    /// [`ErasureDecoder::recover_into`]: any order, no repeats, all indices
    /// in range; erased-slot values are ignored. On `Ok`, `out` holds a
    /// codeword within the implementation's declared guarantee and the
    /// report describes the outcome. On `Err`, `out` keeps its prior
    /// contents.
    ///
    /// # Errors
    ///
    /// Returns the data-dependent failure when no admissible decoded
    /// candidate exists under the declared bound, plus any propagated
    /// lower-level error.
    ///
    /// # Panics
    ///
    /// Panics on wrong word/output length, repeated or out-of-range erased
    /// coordinates, or incompatible prepared-workspace geometry.
    fn decode_into(
        &self,
        received: &[Symbol<Self::Code>],
        erased: &[usize],
        out: &mut [Symbol<Self::Code>],
        workspace: &mut Self::Workspace,
    ) -> Result<Self::Report, Self::Error>;
}
