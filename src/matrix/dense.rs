//! The dense reference representation [`DenseCode`], its prepared workspaces,
//! and its systematic encoder plans.
//!
//! # Presentation and caching policy
//!
//! Each immutable code retains its primary matrix (the supplied generator or
//! check presentation, kept as given — dependent generator rows and redundant
//! check rows are valid presentations) plus exactly one cached `gfm`
//! decomposition of a copy of that primary matrix. Derived structures for
//! queries are prepared once per plan binding inside
//! [`DenseWorkspace`] and reused until the plan changes; nothing eliminates
//! per query. Explicit materialization ([`DenseCode::generator`],
//! [`DenseCode::parity_check`], [`DenseCode::systematic`], and the coordinate
//! operations) may eliminate or multiply once per call, and each documents
//! its cost.
//!
//! # Convention notes
//!
//! - Right-kernel bases come back column-oriented from `gfm` and are
//!   transposed explicitly wherever the row-generator convention needs rows.
//! - Syndrome entries follow the supplied check order; a check presentation
//!   with redundant rows reports its stored row count, not `n - k`.
//! - Coordinate operations report the actual resulting dimension; puncturing
//!   can drop it, shortening solves for the surviving message subspace, and
//!   neither silently pins the old `k`. Results that land on `{0}` or `F^n`
//!   are returned as the actual endpoint states.
//! - The zero/full endpoints are represented by explicit kind tags, so no
//!   zero-row or zero-column matrix is ever decomposed.

use alloc::{sync::Arc, vec, vec::Vec};
use core::convert::Infallible;
use core::fmt;

use fgf::{Elem, FieldBuffer, FieldElem, ops};
use gfm::dense::{Matrix, Ple, mul_into};

use crate::code::{Code, Dimension, Encoder, IncrementalSyndrome, Membership, Symbol, Syndrome};
use crate::error::CodeError;
use crate::operations::{CoordinateMap, validate_coordinates};

/// The transposed matrix, element by element.
fn transpose<F: FieldBuffer>(matrix: &Matrix<F>) -> Result<Matrix<F>, CodeError> {
    let mut out = Matrix::zeros(matrix.cols(), matrix.rows()).map_err(CodeError::from)?;
    for row in 0..matrix.rows() {
        for col in 0..matrix.cols() {
            out.set(col, row, matrix.get(row, col));
        }
    }
    Ok(out)
}

/// The matrix whose columns are those of `matrix` at `keep`, in order.
fn restrict_cols<F: FieldBuffer>(
    matrix: &Matrix<F>,
    keep: &[usize],
) -> Result<Matrix<F>, CodeError> {
    let mut out = Matrix::zeros(matrix.rows(), keep.len()).map_err(CodeError::from)?;
    for (new_col, &old_col) in keep.iter().enumerate() {
        for row in 0..matrix.rows() {
            out.set(row, new_col, matrix.get(row, old_col));
        }
    }
    Ok(out)
}

/// An independent row basis (exactly `k = dimension` rows) spanning the
/// code. Endpoints produce their canonical basis: the zero code the empty
/// `0 × n` matrix, the full space the identity. Generator presentations with
/// dependent rows are reduced through the cached decomposition's RREF;
/// check presentations use the transposed right kernel, whose basis columns
/// are independent by construction.
fn independent_basis<F: FieldBuffer>(code: &DenseCode<F>) -> Result<Matrix<F>, CodeError> {
    match &code.kind {
        Kind::Zero => Matrix::zeros(0, code.n).map_err(CodeError::from),
        Kind::Full => Matrix::identity(code.n).map_err(CodeError::from),
        Kind::Generator(generator, ple, _) => {
            let rank = ple.rank();
            if rank == generator.rows() {
                return Ok(generator.clone());
            }
            // Dependent rows: the leading `rank` RREF rows are an
            // independent basis of the same row space.
            let mut echelon =
                Matrix::zeros(generator.rows(), generator.cols()).map_err(CodeError::from)?;
            ple.rref_into(&mut echelon);
            let mut basis = Matrix::zeros(rank, generator.cols()).map_err(CodeError::from)?;
            for row in 0..rank {
                basis.row_mut(row).copy_from_slice(echelon.row(row));
            }
            Ok(basis)
        }
        Kind::Check(_, ple, _) => {
            let Some(ple) = ple else {
                return Matrix::zeros(0, code.n).map_err(CodeError::from);
            };
            let rank = ple.rank();
            let dimension = code.n - rank;
            if dimension == 0 {
                return Matrix::zeros(0, code.n).map_err(CodeError::from);
            }
            if rank == 0 {
                return Matrix::identity(code.n).map_err(CodeError::from);
            }
            let mut kernel = Matrix::zeros(code.n, dimension).map_err(CodeError::from)?;
            ple.right_kernel_into(&mut kernel);
            transpose(&kernel)
        }
    }
}

/// Generator endpoints normalize to tags. Check presentations retain every
/// supplied row, including at length zero; only nonempty geometry needs PLE.
enum Kind<F: FieldBuffer> {
    /// The zero code `{0}`; no matrices.
    Zero,
    /// The full ambient space `F^n`; no matrices.
    Full,
    /// A row-space presentation: the code is the span of the stored rows,
    /// which may be dependent.
    Generator(Matrix<F>, Ple<F>, Arc<()>),
    /// A kernel presentation: the code is `{c : H·cᵀ = 0}` for the stored
    /// rows, whose count need not be `n - k`.
    Check(Matrix<F>, Option<Ple<F>>, Arc<()>),
}

/// A dense linear code over an `fgf` byte-lane field, backed by
/// [`gfm::dense::Matrix`] with one cached decomposition.
///
/// Construction interprets the supplied presentation faithfully:
/// dependent generator rows span the same subspace with a smaller rank, and
/// redundant or zero check rows are preserved for syndrome queries. The
/// zero code, the full space, and length zero are explicit states reached
/// by normalization, never decompositions of empty matrices.
pub struct DenseCode<F: FieldBuffer> {
    n: usize,
    kind: Kind<F>,
}

impl<F: FieldBuffer> Clone for DenseCode<F> {
    fn clone(&self) -> Self {
        Self {
            n: self.n,
            kind: match &self.kind {
                Kind::Zero => Kind::Zero,
                Kind::Full => Kind::Full,
                Kind::Generator(generator, ple, identity) => {
                    Kind::Generator(generator.clone(), ple.clone(), identity.clone())
                }
                Kind::Check(checks, ple, identity) => {
                    Kind::Check(checks.clone(), ple.clone(), identity.clone())
                }
            },
        }
    }
}

impl<F: FieldBuffer> fmt::Debug for DenseCode<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut builder = f.debug_struct("DenseCode");
        builder.field("field", &F::NAME).field("length", &self.n);
        match &self.kind {
            Kind::Zero => {
                builder.field("kind", &"zero");
            }
            Kind::Full => {
                builder.field("kind", &"full");
            }
            Kind::Generator(generator, ple, _) => {
                builder.field("kind", &"generator");
                builder.field("generator_rows", &generator.rows());
                builder.field("rank", &ple.rank());
            }
            Kind::Check(checks, ple, _) => {
                builder.field("kind", &"check");
                builder.field("check_rows", &checks.rows());
                builder.field("rank", &ple.as_ref().map_or(0, Ple::rank));
            }
        }
        builder.finish()
    }
}

impl<F: FieldBuffer> Code for DenseCode<F> {
    type Field = F;

    fn length(&self) -> usize {
        self.n
    }
}

impl<F: FieldBuffer> Dimension for DenseCode<F> {
    fn dimension(&self) -> usize {
        match &self.kind {
            Kind::Zero => 0,
            Kind::Full => self.n,
            Kind::Generator(_, ple, _) => ple.rank(),
            Kind::Check(_, ple, _) => self.n - ple.as_ref().map_or(0, Ple::rank),
        }
    }
}

impl<F: FieldBuffer> Membership for DenseCode<F> {
    type Workspace = DenseWorkspace<F>;
    type Error = CodeError;

    fn membership_workspace(&self) -> Result<DenseWorkspace<F>, CodeError> {
        DenseCode::workspace(self)
    }

    fn contains(
        &self,
        word: &[Symbol<Self>],
        workspace: &mut Self::Workspace,
    ) -> Result<bool, CodeError> {
        assert_eq!(
            word.len(),
            self.n,
            "DenseCode::contains: word has length {}, expected {}",
            word.len(),
            self.n
        );
        workspace.check(self);
        match &self.kind {
            Kind::Zero => Ok(word.iter().all(|element| element.is_zero())),
            Kind::Full => Ok(true),
            Kind::Generator(..) | Kind::Check(..) => {
                workspace.bind(self)?;
                let bound = workspace.bound.as_mut().expect("prepared checks");
                syndrome_gather_typed(
                    &bound.checks_t,
                    &bound.checks_offsets,
                    &bound.checks_region,
                    word,
                    &mut bound.packed_syndrome,
                );
                Ok(ops::is_zero::<F>(&bound.packed_syndrome))
            }
        }
    }
}

impl<F: FieldBuffer> Syndrome for DenseCode<F> {
    type Workspace = DenseWorkspace<F>;
    type Error = CodeError;

    fn check_count(&self) -> usize {
        match &self.kind {
            Kind::Zero => self.n,
            Kind::Full => 0,
            Kind::Generator(_, ple, _) => self.n - ple.rank(),
            Kind::Check(checks, _, _) => checks.rows(),
        }
    }

    fn syndrome_workspace(&self) -> Result<DenseWorkspace<F>, CodeError> {
        DenseCode::workspace(self)
    }

    fn syndrome_into(
        &self,
        word: &[Symbol<Self>],
        out: &mut [Symbol<Self>],
        workspace: &mut Self::Workspace,
    ) -> Result<(), CodeError> {
        assert_eq!(
            word.len(),
            self.n,
            "DenseCode::syndrome_into: word has length {}, expected {}",
            word.len(),
            self.n
        );
        assert_eq!(
            out.len(),
            self.check_count(),
            "DenseCode::syndrome_into: output has length {}, expected the check count {}",
            out.len(),
            self.check_count()
        );
        workspace.check(self);
        match &self.kind {
            // The zero code's check presentation is the identity: the
            // syndrome is the word itself.
            Kind::Zero => {
                out.copy_from_slice(word);
            }
            Kind::Full => {}
            Kind::Generator(..) | Kind::Check(..) => {
                workspace.bind(self)?;
                let bound = workspace
                    .bound
                    .as_mut()
                    .expect("binding installs the transposed check plan");
                syndrome_gather_typed(
                    &bound.checks_t,
                    &bound.checks_offsets,
                    &bound.checks_region,
                    word,
                    &mut bound.packed_syndrome,
                );
                ops::unpack::<F>(out, &bound.packed_syndrome);
            }
        }
        Ok(())
    }
}

impl<F: FieldBuffer> IncrementalSyndrome for DenseCode<F> {
    fn update_syndrome_into(
        &self,
        coordinate: usize,
        delta: Symbol<Self>,
        syndrome: &mut [Symbol<Self>],
        workspace: &mut Self::Workspace,
    ) -> Result<(), CodeError> {
        assert!(
            coordinate < self.n,
            "DenseCode::update_syndrome_into: coordinate {coordinate} is out of range for length {}",
            self.n
        );
        assert_eq!(
            syndrome.len(),
            self.check_count(),
            "DenseCode::update_syndrome_into: syndrome has length {}, expected the check count {}",
            syndrome.len(),
            self.check_count()
        );
        workspace.check(self);
        match &self.kind {
            Kind::Zero => {
                syndrome[coordinate] = syndrome[coordinate].add(delta);
            }
            Kind::Full => {}
            Kind::Generator(..) | Kind::Check(..) => {
                workspace.bind(self)?;
                if !delta.is_zero() {
                    let bound = workspace
                        .bound
                        .as_mut()
                        .expect("binding installs the transposed check plan");
                    ops::pack::<F>(&mut bound.packed_syndrome, syndrome);
                    ops::mul_add::<F>(
                        &mut bound.packed_syndrome,
                        delta,
                        bound.checks_t.row(coordinate),
                    );
                    ops::unpack::<F>(syndrome, &bound.packed_syndrome);
                }
            }
        }
        Ok(())
    }
}

impl<F: FieldBuffer> DenseCode<F> {
    /// Prepare shape-bound scratch shared by membership and syndrome queries.
    ///
    /// # Errors
    ///
    /// Currently infallible; derived-plan capacity failures occur on first use.
    pub fn workspace(&self) -> Result<DenseWorkspace<F>, CodeError> {
        let mut workspace = DenseWorkspace::default();
        workspace.check(self);
        workspace.bind(self)?;
        Ok(workspace)
    }

    /// Interprets `generator` as a spanning set: the code is its row space.
    ///
    /// Dependent rows are a valid presentation and keep the supplied rows;
    /// the exact rank comes from the cached decomposition. A presentation
    /// whose span collapses to `{0}` (no rows, or only dependent-on-nothing
    /// zero rows) or reaches `F^n` (full rank) normalizes into the
    /// corresponding endpoint state instead of storing a decomposition.
    ///
    /// # Errors
    ///
    /// Currently never: the spanning-set interpretation accepts every
    /// matrix shape, and allocation beyond the allocator's policy follows
    /// the lower layers' documented infallible policy. The fallible shape
    /// keeps the checked-construction surface symmetric with
    /// [`from_pair`](Self::from_pair).
    pub fn from_generator(generator: Matrix<F>) -> Result<Self, CodeError> {
        let length = generator.cols();
        Ok(Self::finish_generator(generator, length))
    }

    /// Interprets `checks` as defining the code by membership
    /// `H·cᵀ = 0`, retaining the supplied check order and any redundancy
    /// for syndrome queries. The dimension is `n - rank(H)`.
    ///
    /// An empty check set describes the full space. Nonempty check
    /// presentations retain all rows, even at rank zero, full rank or length zero.
    ///
    /// # Errors
    ///
    /// Currently never, for the same reason as
    /// [`from_generator`](Self::from_generator).
    pub fn from_parity_check(checks: Matrix<F>) -> Result<Self, CodeError> {
        let length = checks.cols();
        if checks.rows() == 0 {
            return Ok(Self {
                n: length,
                kind: Kind::Full,
            });
        }
        let decomposed = (length != 0).then(|| Ple::decompose(checks.clone()));
        Ok(Self {
            n: length,
            kind: Kind::Check(checks, decomposed, Arc::new(())),
        })
    }

    /// Validates and combines a generator/check pair into one code.
    ///
    /// Validation order: matching widths, orthogonality via
    /// [`fgf::ops::dot_product`] (`G·Hᵀ = 0`, reported at the first violating
    /// entry), then `rank(G) + rank(H) = n`. Orthogonality alone never
    /// establishes an exact pair. The result retains the generator
    /// presentation; the check matrix served validation only.
    ///
    /// # Errors
    ///
    /// - [`CodeError::WidthMismatch`] when the column counts differ.
    /// - [`CodeError::NotOrthogonal`] at the first `(row, col)` whose
    ///   `G·Hᵀ` entry is nonzero.
    /// - [`CodeError::RankSumMismatch`] when the two ranks do not sum to
    ///   the shared length.
    pub fn from_pair(generator: Matrix<F>, checks: Matrix<F>) -> Result<Self, CodeError> {
        if generator.cols() != checks.cols() {
            return Err(CodeError::WidthMismatch {
                generator_cols: generator.cols(),
                check_cols: checks.cols(),
            });
        }
        let length = generator.cols();
        for gen_row in 0..generator.rows() {
            for chk_row in 0..checks.rows() {
                if !ops::dot_product::<F>(generator.row(gen_row), checks.row(chk_row)).is_zero() {
                    return Err(CodeError::NotOrthogonal {
                        row: gen_row,
                        col: chk_row,
                    });
                }
            }
        }
        // Ranks without touching zero-sized geometry: an empty presentation
        // has rank zero by definition, and orthogonality against nothing is
        // vacuous.
        let generator_decomposed = if generator.rows() == 0 || length == 0 {
            None
        } else {
            Some(Ple::decompose(generator.clone()))
        };
        let check_rank = if checks.rows() == 0 || length == 0 {
            0
        } else {
            Ple::decompose(checks).rank()
        };
        let generator_rank = match &generator_decomposed {
            Some(ple) => ple.rank(),
            None => 0,
        };
        if generator_rank + check_rank != length {
            return Err(CodeError::RankSumMismatch {
                generator_rank,
                check_rank,
                length,
            });
        }
        match generator_decomposed {
            Some(decomposed) => Ok(Self::normalize_generator(generator, decomposed, length)),
            None => Ok(Self {
                n: length,
                kind: Kind::Zero,
            }),
        }
    }

    /// Normalize a spanning set without decomposing empty geometry.
    fn finish_generator(generator: Matrix<F>, length: usize) -> Self {
        if generator.rows() == 0 || length == 0 {
            return Self {
                n: length,
                kind: Kind::Zero,
            };
        }
        let decomposed = Ple::decompose(generator.clone());
        Self::normalize_generator(generator, decomposed, length)
    }

    /// Splits a validated decomposition into the stored state.
    fn normalize_generator(generator: Matrix<F>, decomposed: Ple<F>, length: usize) -> Self {
        let rank = decomposed.rank();
        let kind = if rank == 0 {
            Kind::Zero
        } else if rank == length {
            Kind::Full
        } else {
            Kind::Generator(generator, decomposed, Arc::new(()))
        };
        Self { n: length, kind }
    }

    /// Materializes a row-generator matrix for this code.
    ///
    /// A generator-presented code returns its stored rows as supplied —
    /// possibly including dependent rows, whose span is unchanged. A
    /// check-presented code materializes the canonical independent basis:
    /// the transposed right kernel of `H`, which costs one kernel read and
    /// one transposition per call. The zero code yields the empty `0 × n`
    /// spanning set; the full space yields the identity.
    ///
    /// # Errors
    ///
    /// [`CodeError::Capacity`] when the derived geometry cannot be
    /// represented.
    pub fn generator(&self) -> Result<Matrix<F>, CodeError> {
        match &self.kind {
            Kind::Zero => Matrix::zeros(0, self.n).map_err(CodeError::from),
            Kind::Full => Matrix::identity(self.n).map_err(CodeError::from),
            Kind::Generator(generator, _, _) => Ok(generator.clone()),
            Kind::Check(_, ple, _) => {
                let Some(ple) = ple else {
                    return Matrix::zeros(0, self.n).map_err(CodeError::from);
                };
                let rank = ple.rank();
                let dimension = self.n - rank;
                if dimension == 0 {
                    return Matrix::zeros(0, self.n).map_err(CodeError::from);
                }
                if rank == 0 {
                    return Matrix::identity(self.n).map_err(CodeError::from);
                }
                let mut kernel = Matrix::zeros(self.n, dimension).map_err(CodeError::from)?;
                ple.right_kernel_into(&mut kernel);
                transpose(&kernel)
            }
        }
    }

    /// Materializes a parity-check matrix for this code, preserving the
    /// supplied check order and redundancy for check-presented codes.
    /// Generator-presented codes derive the canonical independent check
    /// basis: the transposed right kernel of `G`, costing one kernel read
    /// and one transposition per call. The zero code yields the identity
    /// (every coordinate is an independent check); the full space yields no
    /// checks.
    ///
    /// # Errors
    ///
    /// [`CodeError::Capacity`] when the derived geometry cannot be
    /// represented.
    pub fn parity_check(&self) -> Result<Matrix<F>, CodeError> {
        match &self.kind {
            Kind::Zero => Matrix::identity(self.n).map_err(CodeError::from),
            Kind::Full => Matrix::zeros(0, self.n).map_err(CodeError::from),
            Kind::Generator(_, ple, _) => {
                let rank = ple.rank();
                let mut kernel = Matrix::zeros(self.n, self.n - rank).map_err(CodeError::from)?;
                ple.right_kernel_into(&mut kernel);
                transpose(&kernel)
            }
            Kind::Check(checks, _, _) => Ok(checks.clone()),
        }
    }

    /// The default information coordinates, in ascending order.
    ///
    /// For generator presentations this is the cached decomposition's column
    /// rank profile: the lexicographically smallest set of independent
    /// columns, as documented by `gfm`. For check presentations it is the
    /// complement of that profile: the free coordinates of the reduced check
    /// system determine every codeword, so they form an information set. For
    /// the endpoints it is empty (zero code) or all coordinates in ascending
    /// order (full space). The ordering is this documented convention, not
    /// an inference from internal permutations.
    #[must_use]
    pub fn default_information_set(&self) -> Vec<usize> {
        match &self.kind {
            Kind::Zero => Vec::new(),
            Kind::Full => (0..self.n).collect(),
            Kind::Generator(_, ple, _) => ple.col_rank_profile().to_vec(),
            Kind::Check(_, ple, _) => {
                let Some(ple) = ple else { return Vec::new() };
                let mut is_pivot = vec![false; self.n];
                for &column in ple.col_rank_profile() {
                    is_pivot[column] = true;
                }
                (0..self.n).filter(|column| !is_pivot[*column]).collect()
            }
        }
    }

    /// Prepares a systematic encoder plan for the requested information
    /// coordinates.
    ///
    /// `information` must list exactly `k = dimension` distinct in-range
    /// coordinates; the requested order is preserved — the encoded codeword
    /// satisfies `output[information[j]] == message[j]`. Preparation
    /// materializes the transform `G_I⁻¹·G` over an independent generator
    /// basis `G` (one small `k × k` elimination, one inversion, one
    /// multiplication per plan) and the caller keeps the resulting plan.
    /// The zero code's only plan has the empty information set and encodes
    /// the empty message to the zero word.
    ///
    /// # Errors
    ///
    /// - [`CodeError::NotInformationSet`] when the correctly shaped
    ///   candidate restricts to a singular generator submatrix.
    /// - [`CodeError::Capacity`] when the plan geometry cannot be
    ///   represented.
    ///
    /// # Panics
    ///
    /// Panics when `information`'s length differs from the dimension, or
    /// when an entry is out of range or repeats.
    pub fn systematic<'a>(
        &'a self,
        information: &[usize],
    ) -> Result<SystematicEncoder<'a, F>, CodeError> {
        let dimension = self.dimension();
        assert_eq!(
            information.len(),
            dimension,
            "DenseCode::systematic: information set has {} coordinates, expected exactly the dimension {}",
            information.len(),
            dimension
        );
        validate_coordinates("DenseCode::systematic", information, self.n);
        if dimension == 0 {
            // Any dimension-zero state — the zero code at any length or the
            // length-zero endpoint — has only the empty message; its plan
            // carries an empty information set and a row-less transform that
            // is never decomposed.
            return Ok(SystematicEncoder {
                code: self,
                info: Vec::new(),
                transform: Matrix::zeros(0, self.n).map_err(CodeError::from)?,
                parity_coords: (0..self.n).collect(),
                parity_contiguous_start: if self.n > 0 { Some(0) } else { None },
                parity_region: Vec::new(),
                parity_offsets: Vec::new(),
            });
        }
        let basis = if matches!(self.kind, Kind::Full) {
            Matrix::identity(self.n).map_err(CodeError::from)?
        } else {
            independent_basis(self)?
        };
        let restricted = restrict_cols(&basis, information)?;
        let decomposed = Ple::decompose(restricted);
        let mut inverse = Matrix::zeros(dimension, dimension).map_err(CodeError::from)?;
        if decomposed.inverse_into(&mut inverse).is_err() {
            return Err(CodeError::NotInformationSet);
        }
        let mut transform = Matrix::zeros(dimension, self.n).map_err(CodeError::from)?;
        mul_into(&mut transform, &inverse, &basis);
        let (parity_coords, parity_contiguous_start, parity_region, parity_offsets) =
            build_parity_gather::<F>(self.n, information, &transform);
        Ok(SystematicEncoder {
            code: self,
            info: information.to_vec(),
            transform,
            parity_coords,
            parity_contiguous_start,
            parity_region,
            parity_offsets,
        })
    }

    /// The dual code `C⊥`, with the same length.
    ///
    /// The zero code dualizes to the full space and back; a generator-
    /// presented code dualizes through the transposed right kernel of `G`
    /// (one kernel read plus one transposition, then the usual generator
    /// construction); a check-presented code's dual is simply the row space
    /// of `H`, valid even with redundant rows. Dualizing twice returns the
    /// original subspace.
    ///
    /// # Errors
    ///
    /// [`CodeError::Capacity`] when a derived geometry cannot be
    /// represented.
    pub fn dual(&self) -> Result<Self, CodeError> {
        match &self.kind {
            Kind::Zero => Ok(Self {
                n: self.n,
                kind: Kind::Full,
            }),
            Kind::Full => Ok(Self {
                n: self.n,
                kind: Kind::Zero,
            }),
            Kind::Generator(_, ple, _) => {
                let rank = ple.rank();
                let mut kernel = Matrix::zeros(self.n, self.n - rank).map_err(CodeError::from)?;
                ple.right_kernel_into(&mut kernel);
                let dual_generator = transpose(&kernel)?;
                Self::from_generator(dual_generator)
            }
            Kind::Check(checks, _, _) => Self::from_generator(checks.clone()),
        }
    }

    /// Punctures at the caller's ordered selection: keeps exactly the
    /// coordinates named by `keep`, in that order, and drops the rest.
    ///
    /// The projected code is the row space of the column-restricted
    /// generator; for check-presented codes the independent basis is
    /// materialized first, because restricting checks alone does not
    /// describe the projection. The dimension can drop — removing columns
    /// does not preserve `k` — and the result reports its actual rank; a
    /// collapse to `{0}` or a reach of `F^{keep}` lands on the endpoint
    /// states. Cost: one column restriction and one decomposition per call.
    ///
    /// # Errors
    ///
    /// [`CodeError::Capacity`] when a derived geometry cannot be
    /// represented.
    ///
    /// # Panics
    ///
    /// Panics when an entry of `keep` is out of range or repeats.
    pub fn puncture(&self, keep: &[usize]) -> Result<(Self, CoordinateMap), CodeError> {
        validate_coordinates("DenseCode::puncture", keep, self.n);
        let map = CoordinateMap::puncture(keep, self.n);
        let new_length = keep.len();
        match &self.kind {
            Kind::Zero => Ok((
                Self {
                    n: new_length,
                    kind: Kind::Zero,
                },
                map,
            )),
            Kind::Full => Ok((
                Self {
                    n: new_length,
                    kind: Kind::Full,
                },
                map,
            )),
            Kind::Generator(generator, _, _) => {
                if new_length == 0 {
                    return Ok((
                        Self {
                            n: 0,
                            kind: Kind::Zero,
                        },
                        map,
                    ));
                }
                let punctured = restrict_cols(generator, keep)?;
                Ok((Self::finish_generator(punctured, new_length), map))
            }
            Kind::Check(..) => {
                if new_length == 0 {
                    return Ok((
                        Self {
                            n: 0,
                            kind: Kind::Zero,
                        },
                        map,
                    ));
                }
                let basis = independent_basis(self)?;
                let punctured = restrict_cols(&basis, keep)?;
                Ok((Self::finish_generator(punctured, new_length), map))
            }
        }
    }

    /// Shortens at the selected coordinates: constrains them to zero in the
    /// parent code, solves for the surviving message subspace, and removes
    /// them. This is not puncturing.
    ///
    /// With `B` an independent generator basis and `M = B[:, removed]`, the
    /// surviving messages are `{m : m·M = 0}`, whose basis comes from the
    /// right kernel of `Mᵀ`; the new generator is that basis multiplied by
    /// `B` and column-restricted to the complement. Cost: one basis
    /// materialization (for check presentations), one `s × k` elimination,
    /// one kernel read, one multiplication, and one final decomposition per
    /// call. The dimension drops by `rank(M)` — it is never pinned to the
    /// old `k` — and a total collapse or a reach of `F^{new length}` lands
    /// on the endpoint states. Shortening at `k` independent coordinates
    /// yields the zero code; removing every coordinate yields length zero.
    ///
    /// # Errors
    ///
    /// [`CodeError::Capacity`] when a derived geometry cannot be
    /// represented.
    ///
    /// # Panics
    ///
    /// Panics when an entry of `removed` is out of range or repeats.
    pub fn shorten(&self, removed: &[usize]) -> Result<(Self, CoordinateMap), CodeError> {
        validate_coordinates("DenseCode::shorten", removed, self.n);
        let map = CoordinateMap::shorten(removed, self.n);
        let new_length = map.new_length();
        match &self.kind {
            Kind::Zero => {
                return Ok((
                    Self {
                        n: new_length,
                        kind: Kind::Zero,
                    },
                    map,
                ));
            }
            Kind::Full => {
                return Ok((
                    Self {
                        n: new_length,
                        kind: Kind::Full,
                    },
                    map,
                ));
            }
            Kind::Generator(..) | Kind::Check(..) => {}
        }
        if removed.is_empty() {
            return Ok((self.clone(), map));
        }
        if new_length == 0 {
            return Ok((
                Self {
                    n: 0,
                    kind: Kind::Zero,
                },
                map,
            ));
        }
        let basis = independent_basis(self)?;
        let dimension = basis.rows();
        if dimension == 0 {
            return Ok((
                Self {
                    n: new_length,
                    kind: Kind::Zero,
                },
                map,
            ));
        }
        // Constrained-message system: m · basis[:, removed] = 0.
        let constrained = restrict_cols(&basis, removed)?;
        let transposed = transpose(&constrained)?;
        let decomposed = Ple::decompose(transposed);
        let rank = decomposed.rank();
        let free = dimension - rank;
        if free == 0 {
            return Ok((
                Self {
                    n: new_length,
                    kind: Kind::Zero,
                },
                map,
            ));
        }
        let mut kernel = Matrix::zeros(dimension, free).map_err(CodeError::from)?;
        decomposed.right_kernel_into(&mut kernel);
        let message_basis = transpose(&kernel)?;
        let mut product = Matrix::zeros(free, self.n).map_err(CodeError::from)?;
        mul_into(&mut product, &message_basis, &basis);
        let mut is_removed = vec![false; self.n];
        for &coordinate in removed {
            is_removed[coordinate] = true;
        }
        let retained: Vec<usize> = (0..self.n)
            .filter(|coordinate| !is_removed[*coordinate])
            .collect();
        let shortened = restrict_cols(&product, &retained)?;
        Ok((Self::finish_generator(shortened, new_length), map))
    }

    /// Permutes coordinates according to `new_to_old`: new coordinate `j`
    /// takes old coordinate `new_to_old[j]`, which must be a bijection on
    /// the full length. Generators and checks are permuted consistently, so
    /// membership is preserved under the coordinate correspondence, and the
    /// rank — hence the dimension — is unchanged. Cost: one column
    /// restriction and one fresh decomposition per call.
    ///
    /// Returns the permuted code and its [`CoordinateMap`].
    ///
    /// # Panics
    ///
    /// Panics unless `new_to_old` is a validated bijection: exactly `n`
    /// entries, all in range, all distinct.
    #[must_use]
    pub fn permute(&self, new_to_old: &[usize]) -> (Self, CoordinateMap) {
        let map = CoordinateMap::permute(new_to_old, self.n);
        let kind = match &self.kind {
            Kind::Zero => Kind::Zero,
            Kind::Full => Kind::Full,
            Kind::Generator(generator, _, _) => {
                let permuted = restrict_cols(generator, new_to_old).expect(
                    "DenseCode::permute: the permuted geometry equals the source geometry and must be representable",
                );
                let decomposed = Ple::decompose(permuted.clone());
                Kind::Generator(permuted, decomposed, Arc::new(()))
            }
            Kind::Check(checks, _, _) => {
                let permuted = restrict_cols(checks, new_to_old).expect(
                    "DenseCode::permute: the permuted geometry equals the source geometry and must be representable",
                );
                let decomposed = (self.n != 0).then(|| Ple::decompose(permuted.clone()));
                Kind::Check(permuted, decomposed, Arc::new(()))
            }
        };
        (Self { n: self.n, kind }, map)
    }

    /// Packed fast-path membership test: `word` holds `n` field elements in
    /// `fgf` packed little-endian byte lanes (`n * F::BYTES` bytes).
    ///
    /// # Errors
    ///
    /// Propagates binding/preparation capacity errors; membership itself
    /// never fails mathematically.
    ///
    /// # Panics
    ///
    /// Panics when `word.len()` differs from `n * F::BYTES` or when the
    /// workspace geometry is incompatible with this code.
    pub fn contains_packed(
        &self,
        word: &[u8],
        workspace: &mut DenseWorkspace<F>,
    ) -> Result<bool, CodeError> {
        let expected = self.n * F::BYTES;
        assert_eq!(
            word.len(),
            expected,
            "DenseCode::contains_packed: word has {} bytes, expected {expected}",
            word.len()
        );
        workspace.check(self);
        match &self.kind {
            Kind::Zero => Ok(ops::is_zero::<F>(word)),
            Kind::Full => Ok(true),
            Kind::Generator(..) | Kind::Check(..) => {
                workspace.bind(self)?;
                let bound = workspace.bound.as_mut().expect("prepared checks");
                syndrome_gather_packed(
                    &bound.checks_t,
                    &bound.checks_offsets,
                    &bound.checks_region,
                    &mut bound.word_elems,
                    word,
                    &mut bound.packed_syndrome,
                );
                Ok(ops::is_zero::<F>(&bound.packed_syndrome))
            }
        }
    }

    /// Packed fast-path syndrome: `word` holds `n` packed elements and `out`
    /// receives `check_count` packed canonical elements.
    ///
    /// # Errors
    ///
    /// Propagates binding/preparation capacity errors.
    ///
    /// # Panics
    ///
    /// Panics when `word.len()` differs from `n * F::BYTES`, when `out.len()`
    /// differs from `check_count * F::BYTES`, or when the workspace geometry
    /// is incompatible with this code.
    pub fn syndrome_into_packed(
        &self,
        word: &[u8],
        out: &mut [u8],
        workspace: &mut DenseWorkspace<F>,
    ) -> Result<(), CodeError> {
        let expected_word = self.n * F::BYTES;
        assert_eq!(
            word.len(),
            expected_word,
            "DenseCode::syndrome_into_packed: word has {} bytes, expected {expected_word}",
            word.len()
        );
        let expected_out = self.check_count() * F::BYTES;
        assert_eq!(
            out.len(),
            expected_out,
            "DenseCode::syndrome_into_packed: output has {} bytes, expected {expected_out}",
            out.len()
        );
        workspace.check(self);
        match &self.kind {
            Kind::Zero => {
                ops::canonicalize_into::<F>(out, word);
            }
            Kind::Full => {}
            Kind::Generator(..) | Kind::Check(..) => {
                workspace.bind(self)?;
                let bound = workspace.bound.as_mut().expect("prepared checks");
                syndrome_gather_packed(
                    &bound.checks_t,
                    &bound.checks_offsets,
                    &bound.checks_region,
                    &mut bound.word_elems,
                    word,
                    out,
                );
            }
        }
        Ok(())
    }
}

fn build_matrix_gather<F: FieldBuffer>(matrix: &Matrix<F>) -> (Vec<u8>, Vec<u32>) {
    let rows = matrix.rows();
    let row_bytes = matrix.cols() * F::BYTES;
    if rows == 0 || row_bytes == 0 {
        return (Vec::new(), Vec::new());
    }
    let Some(total) = rows.checked_mul(row_bytes) else {
        return (Vec::new(), Vec::new());
    };
    if total > u32::MAX as usize {
        return (Vec::new(), Vec::new());
    }
    let mut region = Vec::with_capacity(total);
    let mut offsets = Vec::with_capacity(rows);
    for r in 0..rows {
        // `total <= u32::MAX` was checked above, so every row offset fits.
        #[allow(clippy::cast_possible_truncation)]
        offsets.push((r * row_bytes) as u32);
        region.extend_from_slice(matrix.row(r));
    }
    (region, offsets)
}

fn build_parity_gather<F: FieldBuffer>(
    n: usize,
    info: &[usize],
    transform: &Matrix<F>,
) -> (Vec<usize>, Option<usize>, Vec<u8>, Vec<u32>) {
    let mut is_info = vec![false; n];
    for &coord in info {
        is_info[coord] = true;
    }
    let parity_coords: Vec<usize> = (0..n).filter(|&c| !is_info[c]).collect();
    let p = parity_coords.len();
    let parity_contiguous_start = if p == 0 {
        None
    } else if parity_coords.windows(2).all(|pair| pair[0] + 1 == pair[1]) {
        Some(parity_coords[0])
    } else {
        None
    };
    let k = info.len();
    let row_bytes = p * F::BYTES;
    if k == 0 || row_bytes == 0 {
        return (
            parity_coords,
            parity_contiguous_start,
            Vec::new(),
            Vec::new(),
        );
    }
    let Some(total) = k.checked_mul(row_bytes) else {
        return (
            parity_coords,
            parity_contiguous_start,
            Vec::new(),
            Vec::new(),
        );
    };
    if total > u32::MAX as usize {
        return (
            parity_coords,
            parity_contiguous_start,
            Vec::new(),
            Vec::new(),
        );
    }
    let mut region = Vec::with_capacity(total);
    let mut offsets = Vec::with_capacity(k);
    for r in 0..k {
        // `total <= u32::MAX` was checked above, so every row offset fits.
        #[allow(clippy::cast_possible_truncation)]
        offsets.push((r * row_bytes) as u32);
        let full_row = transform.row(r);
        for &coord in &parity_coords {
            let start = coord * F::BYTES;
            region.extend_from_slice(&full_row[start..start + F::BYTES]);
        }
    }
    (parity_coords, parity_contiguous_start, region, offsets)
}

/// Computes `message · parity_rows` into `dst` (canonical lanes), decoding
/// packed message elements in 256-element stack chunks so `k > 256` stays on
/// the gathered `fgf::ops` path.
fn gather_parity_packed<F: FieldBuffer>(
    dst: &mut [u8],
    message_packed: &[u8],
    parity_offsets: &[u32],
    parity_region: &[u8],
) {
    let mut msg_elems = [Elem::<F>::ZERO; 256];
    let mut base = 0;
    let k = parity_offsets.len();
    while base < k {
        let count = (k - base).min(256);
        let byte_start = base * F::BYTES;
        let byte_end = (base + count) * F::BYTES;
        for (slot, lane) in msg_elems[..count]
            .iter_mut()
            .zip(message_packed[byte_start..byte_end].chunks_exact(F::BYTES))
        {
            *slot = F::decode(lane);
        }
        let offsets = &parity_offsets[base..base + count];
        if base == 0 {
            ops::mul_into_gather_offsets::<F>(dst, &msg_elems[..count], offsets, parity_region);
        } else {
            ops::mul_add_gather_offsets::<F>(dst, &msg_elems[..count], offsets, parity_region);
        }
        base += count;
    }
    ops::canonicalize_assign::<F>(dst);
}

/// Computes `word · checks_t` (equivalently `H · wordᵀ`) into `out_packed`
/// using `fgf`'s fused `mul_into_gather_offsets` kernel.
fn syndrome_gather_typed<F: FieldBuffer>(
    checks_t: &Matrix<F>,
    checks_offsets: &[u32],
    checks_region: &[u8],
    word: &[Elem<F>],
    out_packed: &mut [u8],
) {
    if !checks_offsets.is_empty() {
        ops::mul_into_gather_offsets::<F>(out_packed, word, checks_offsets, checks_region);
        ops::canonicalize_assign::<F>(out_packed);
        return;
    }
    out_packed.fill(0);
    for (col, &value) in word.iter().enumerate() {
        if !value.is_zero() {
            ops::mul_add::<F>(out_packed, value, checks_t.row(col));
        }
    }
    ops::canonicalize_assign::<F>(out_packed);
}

/// Packed-input counterpart of [`syndrome_gather_typed`].
fn syndrome_gather_packed<F: FieldBuffer>(
    checks_t: &Matrix<F>,
    checks_offsets: &[u32],
    checks_region: &[u8],
    word_elems: &mut Vec<Elem<F>>,
    word_packed: &[u8],
    out_packed: &mut [u8],
) {
    if !checks_offsets.is_empty() {
        word_elems.clear();
        for lane in word_packed.chunks_exact(F::BYTES) {
            word_elems.push(F::decode(lane));
        }
        ops::mul_into_gather_offsets::<F>(out_packed, word_elems, checks_offsets, checks_region);
        ops::canonicalize_assign::<F>(out_packed);
        return;
    }
    out_packed.fill(0);
    for (col, lane) in word_packed.chunks_exact(F::BYTES).enumerate() {
        let value = F::decode(lane);
        if !value.is_zero() {
            ops::mul_add::<F>(out_packed, value, checks_t.row(col));
        }
    }
    ops::canonicalize_assign::<F>(out_packed);
}

/// Shape-bound scratch that caches an immutable derived check plan on demand.
/// The source identity is reference-counted, so reuse across different codes
/// never compares or copies the primary matrix and cannot suffer address reuse.
///
/// [`Default::default`] creates an unbound workspace that latches onto the
/// `(length, dimension)` geometry of the first code it is used with; subsequent
/// calls with a different geometry panic.
pub struct DenseWorkspace<F: FieldBuffer> {
    geometry: Option<(usize, usize)>,
    bound: Option<Bound<F>>,
}

struct Bound<F: FieldBuffer> {
    identity: Arc<()>,
    checks_t: Matrix<F>,
    checks_region: Vec<u8>,
    checks_offsets: Vec<u32>,
    word_elems: Vec<Elem<F>>,
    packed_syndrome: Vec<u8>,
}

impl<F: FieldBuffer> Bound<F> {
    fn new(identity: Arc<()>, checks_t: Matrix<F>, checks: usize) -> Self {
        let (checks_region, checks_offsets) = build_matrix_gather(&checks_t);
        let n = checks_t.rows();
        Self {
            identity,
            checks_t,
            checks_region,
            checks_offsets,
            word_elems: Vec::with_capacity(n),
            packed_syndrome: vec![0u8; checks * F::BYTES],
        }
    }
}

impl<F: FieldBuffer> Default for DenseWorkspace<F> {
    fn default() -> Self {
        Self {
            geometry: None,
            bound: None,
        }
    }
}

impl<F: FieldBuffer> fmt::Debug for DenseWorkspace<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DenseWorkspace")
            .field("geometry", &self.geometry)
            .field("prepared", &self.bound.is_some())
            .finish()
    }
}

impl<F: FieldBuffer> DenseWorkspace<F> {
    fn check(&mut self, code: &DenseCode<F>) {
        let shape = (code.length(), code.dimension());
        if let Some(expected) = self.geometry {
            assert_eq!(expected, shape, "DenseWorkspace: incompatible geometry");
        } else {
            self.geometry = Some(shape);
        }
    }
    fn bind(&mut self, code: &DenseCode<F>) -> Result<(), CodeError> {
        match &code.kind {
            Kind::Zero | Kind::Full => Ok(()),
            Kind::Generator(_, ple, identity) => {
                if self
                    .bound
                    .as_ref()
                    .is_some_and(|bound| Arc::ptr_eq(&bound.identity, identity))
                {
                    return Ok(());
                }
                let checks = code.n - ple.rank();
                let mut kernel = Matrix::zeros(code.n, checks).map_err(CodeError::from)?;
                ple.right_kernel_into(&mut kernel);
                self.bound = Some(Bound::new(identity.clone(), kernel, checks));
                Ok(())
            }
            Kind::Check(checks, _, identity) => {
                if self
                    .bound
                    .as_ref()
                    .is_some_and(|bound| Arc::ptr_eq(&bound.identity, identity))
                {
                    return Ok(());
                }
                let check_rows = checks.rows();
                let checks_t = transpose(checks)?;
                self.bound = Some(Bound::new(identity.clone(), checks_t, check_rows));
                Ok(())
            }
        }
    }
}

/// Reusable scratch for zero-allocation steady-state SIMD encoding via
/// [`SystematicEncoder`].
pub struct DenseEncodeWorkspace<F: FieldBuffer> {
    geometry: (usize, usize),
    packed_out: Vec<u8>,
    field: core::marker::PhantomData<F>,
}

impl<F: FieldBuffer> fmt::Debug for DenseEncodeWorkspace<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DenseEncodeWorkspace")
            .field("field", &F::NAME)
            .field("geometry", &self.geometry)
            .finish_non_exhaustive()
    }
}

impl<F: FieldBuffer> DenseEncodeWorkspace<F> {
    fn new(code: &DenseCode<F>) -> Self {
        Self {
            geometry: (code.length(), code.dimension()),
            packed_out: vec![0u8; code.length() * F::BYTES],
            field: core::marker::PhantomData,
        }
    }

    fn check(&self, code: &DenseCode<F>) {
        let shape = (code.length(), code.dimension());
        assert_eq!(
            self.geometry, shape,
            "DenseEncodeWorkspace: incompatible geometry"
        );
    }
}

/// A kept systematic encoder plan for one [`DenseCode`]: the requested
/// information order plus the transform `G_I⁻¹·G`.
///
/// Encoding is `c = m·transform`, so `output[information[j]] == message[j]`
/// by construction. Plans borrow their code and own their transform; build
/// one per information set and keep it. The zero code's plan carries the
/// empty information set; its transform holds no rows.
pub struct SystematicEncoder<'a, F: FieldBuffer> {
    code: &'a DenseCode<F>,
    info: Vec<usize>,
    transform: Matrix<F>,
    parity_coords: Vec<usize>,
    parity_contiguous_start: Option<usize>,
    parity_region: Vec<u8>,
    parity_offsets: Vec<u32>,
}

impl<F: FieldBuffer> Clone for SystematicEncoder<'_, F> {
    fn clone(&self) -> Self {
        Self {
            code: self.code,
            info: self.info.clone(),
            transform: self.transform.clone(),
            parity_coords: self.parity_coords.clone(),
            parity_contiguous_start: self.parity_contiguous_start,
            parity_region: self.parity_region.clone(),
            parity_offsets: self.parity_offsets.clone(),
        }
    }
}

impl<F: FieldBuffer> fmt::Debug for SystematicEncoder<'_, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SystematicEncoder")
            .field("field", &F::NAME)
            .field("information", &self.info)
            .field("transform", &self.transform)
            .finish()
    }
}

impl<F: FieldBuffer> SystematicEncoder<'_, F> {
    /// The requested information coordinates, in the preserved order.
    #[must_use]
    pub fn information_set(&self) -> &[usize] {
        &self.info
    }

    /// Extracts the message from a codeword by gathering the information
    /// coordinates: `out[j] = word[information[j]]`.
    ///
    /// Extracting coefficients relative to a different basis is a separate
    /// operation, not this gathering.
    ///
    /// # Panics
    ///
    /// Panics when `word.len()` differs from the code length or `out.len()`
    /// from the information-set size.
    pub fn extract_into(&self, word: &[Elem<F>], out: &mut [Elem<F>]) {
        assert_eq!(
            word.len(),
            self.code.length(),
            "SystematicEncoder::extract_into: word has length {}, expected the code length {}",
            word.len(),
            self.code.length()
        );
        assert_eq!(
            out.len(),
            self.info.len(),
            "SystematicEncoder::extract_into: output has length {}, expected the information-set size {}",
            out.len(),
            self.info.len()
        );
        for (slot, &coordinate) in out.iter_mut().zip(&self.info) {
            *slot = word[coordinate];
        }
    }

    /// Packed fast-path encoding: `message` holds `k` message elements (or
    /// packed little-endian byte lanes via [`encode_packed_into`](Self::encode_packed_into))
    /// and writes the canonical `n * F::BYTES`-byte codeword into `out` via
    /// `fgf`'s SIMD `mul_add` kernel with zero scratch allocation.
    ///
    /// # Panics
    ///
    /// Panics when `message.len()` differs from the information-set size or
    /// `out.len()` differs from `n * F::BYTES`.
    pub fn encode_into_packed(&self, message: &[Elem<F>], out: &mut [u8]) {
        assert_eq!(
            message.len(),
            self.info.len(),
            "SystematicEncoder::encode_into_packed: message has length {}, expected the information-set size {}",
            message.len(),
            self.info.len()
        );
        let expected_out = self.code.length() * F::BYTES;
        assert_eq!(
            out.len(),
            expected_out,
            "SystematicEncoder::encode_into_packed: output has {} bytes, expected {expected_out}",
            out.len()
        );
        let p = self.parity_coords.len();
        let parity_bytes = p * F::BYTES;
        if p == 0 {
            for (&coord, &val) in self.info.iter().zip(message) {
                let start = coord * F::BYTES;
                F::encode(&mut out[start..start + F::BYTES], val);
            }
            return;
        }
        if !self.parity_offsets.is_empty() {
            if let Some(start) = self.parity_contiguous_start {
                for (&coord, &val) in self.info.iter().zip(message) {
                    let off = coord * F::BYTES;
                    F::encode(&mut out[off..off + F::BYTES], val);
                }
                let dst = &mut out[start * F::BYTES..(start + p) * F::BYTES];
                ops::mul_into_gather_offsets::<F>(
                    dst,
                    message,
                    &self.parity_offsets,
                    &self.parity_region,
                );
                ops::canonicalize_assign::<F>(dst);
                return;
            }
            if parity_bytes <= 4096 {
                let mut stack_buf = [0u8; 4096];
                let dst = &mut stack_buf[..parity_bytes];
                ops::mul_into_gather_offsets::<F>(
                    dst,
                    message,
                    &self.parity_offsets,
                    &self.parity_region,
                );
                ops::canonicalize_assign::<F>(dst);
                for (&coord, &val) in self.info.iter().zip(message) {
                    let off = coord * F::BYTES;
                    F::encode(&mut out[off..off + F::BYTES], val);
                }
                for (idx, &coord) in self.parity_coords.iter().enumerate() {
                    let dst_off = coord * F::BYTES;
                    let src_off = idx * F::BYTES;
                    out[dst_off..dst_off + F::BYTES]
                        .copy_from_slice(&dst[src_off..src_off + F::BYTES]);
                }
                return;
            }
        }
        out.fill(0);
        for (row, &coefficient) in message.iter().enumerate() {
            if !coefficient.is_zero() {
                ops::mul_add::<F>(out, coefficient, self.transform.row(row));
            }
        }
        ops::canonicalize_assign::<F>(out);
    }

    /// Fully packed fast-path encoding: both `message` (`k * F::BYTES` bytes)
    /// and `out` (`n * F::BYTES` bytes) are in `fgf` packed byte-lane layout.
    /// Messages with `k > 256` are processed in 256-element stack chunks
    /// through `fgf::ops::mul_into_gather_offsets` and
    /// `fgf::ops::mul_add_gather_offsets`.
    ///
    /// # Panics
    ///
    /// Panics when `message.len()` differs from `k * F::BYTES` or `out.len()`
    /// differs from `n * F::BYTES`.
    pub fn encode_packed_into(&self, message: &[u8], out: &mut [u8]) {
        let expected_msg = self.info.len() * F::BYTES;
        assert_eq!(
            message.len(),
            expected_msg,
            "SystematicEncoder::encode_packed_into: message has {} bytes, expected {expected_msg}",
            message.len()
        );
        let expected_out = self.code.length() * F::BYTES;
        assert_eq!(
            out.len(),
            expected_out,
            "SystematicEncoder::encode_packed_into: output has {} bytes, expected {expected_out}",
            out.len()
        );
        let p = self.parity_coords.len();
        let parity_bytes = p * F::BYTES;
        if p == 0 {
            for (&coord, lane) in self.info.iter().zip(message.chunks_exact(F::BYTES)) {
                let off = coord * F::BYTES;
                F::encode(&mut out[off..off + F::BYTES], F::decode(lane));
            }
            return;
        }
        if !self.parity_offsets.is_empty() {
            if let Some(start) = self.parity_contiguous_start {
                for (&coord, lane) in self.info.iter().zip(message.chunks_exact(F::BYTES)) {
                    let off = coord * F::BYTES;
                    F::encode(&mut out[off..off + F::BYTES], F::decode(lane));
                }
                let dst = &mut out[start * F::BYTES..(start + p) * F::BYTES];
                gather_parity_packed::<F>(dst, message, &self.parity_offsets, &self.parity_region);
                return;
            }
            if parity_bytes <= 4096 {
                let mut stack_buf = [0u8; 4096];
                let dst = &mut stack_buf[..parity_bytes];
                gather_parity_packed::<F>(dst, message, &self.parity_offsets, &self.parity_region);
                for (&coord, lane) in self.info.iter().zip(message.chunks_exact(F::BYTES)) {
                    let off = coord * F::BYTES;
                    F::encode(&mut out[off..off + F::BYTES], F::decode(lane));
                }
                for (idx, &coord) in self.parity_coords.iter().enumerate() {
                    let dst_off = coord * F::BYTES;
                    let src_off = idx * F::BYTES;
                    out[dst_off..dst_off + F::BYTES]
                        .copy_from_slice(&dst[src_off..src_off + F::BYTES]);
                }
                return;
            }
        }
        out.fill(0);
        for (row, lane) in message.chunks_exact(F::BYTES).enumerate() {
            let coefficient = F::decode(lane);
            if !coefficient.is_zero() {
                ops::mul_add::<F>(out, coefficient, self.transform.row(row));
            }
        }
        ops::canonicalize_assign::<F>(out);
    }
}

impl<F: FieldBuffer> Encoder for SystematicEncoder<'_, F> {
    type Code = DenseCode<F>;
    type Workspace = DenseEncodeWorkspace<F>;
    type Error = Infallible;

    fn code(&self) -> &Self::Code {
        self.code
    }

    fn encoder_workspace(&self) -> Result<DenseEncodeWorkspace<F>, Infallible> {
        Ok(DenseEncodeWorkspace::new(self.code))
    }

    fn encode_into(
        &self,
        message: &[Symbol<Self::Code>],
        out: &mut [Symbol<Self::Code>],
        workspace: &mut DenseEncodeWorkspace<F>,
    ) -> Result<(), Infallible> {
        assert_eq!(
            message.len(),
            self.info.len(),
            "SystematicEncoder::encode_into: message has length {}, expected the information-set size {}",
            message.len(),
            self.info.len()
        );
        assert_eq!(
            out.len(),
            self.code.length(),
            "SystematicEncoder::encode_into: output has length {}, expected the code length {}",
            out.len(),
            self.code.length()
        );
        workspace.check(self.code);
        self.encode_into_packed(message, &mut workspace.packed_out);
        ops::unpack::<F>(out, &workspace.packed_out);
        Ok(())
    }
}
