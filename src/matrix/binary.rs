//! The bit-packed GF(2) reference representation [`BinaryCode`], its
//! prepared workspaces, packed entry points, and systematic encoder plans.
//!
//! Elimination is native to the bit domain: [`gfm::bits::BitMatrix`] with
//! [`gfm::bits::Ple`], never a conversion to or from dense storage. The
//! typed scalar seam uses the canonical degree-one `fgf` field [`Gf2`], the
//! same presentation the `fgf` bit-domain kernels return. Packed entry
//! points take and return LSB-first buffers in the [`fgf::ops::bits`]
//! layout; padding bits past the declared count are ignored on input, and
//! surplus bytes past the written region are left untouched on output. One
//! byte per symbol and one bit per symbol are never confused: the only
//! bridges between the typed and packed worlds are [`word_to_packed`] and
//! [`packed_to_word`].
//!
//! The presentation, caching, endpoint, ordering, and coordinate-operation
//! policies match [`DenseCode`](super::DenseCode); see that module's notes.
//! The bit domain exposes no matrix product, so derived transforms
//! (`T = G_I⁻¹·G`, shortened generators) accumulate selected rows through
//! [`xor_row_into`]-style XOR steps built on `set`/`get`, and syndromes use
//! the [`fgf::ops::bits::dot_product`] parity kernel.

use alloc::{sync::Arc, vec, vec::Vec};
use core::convert::Infallible;

use fgf::ops::bits;
use fgf::{Elem, FiniteField, binary::Polynomial};
use gfm::bits::{BitMatrix, Ple, PleScratch};

use crate::code::{Code, Dimension, Encoder, Membership, Symbol, Syndrome};
use crate::error::CodeError;
use crate::operations::{CoordinateMap, validate_coordinates};

/// The canonical degree-one `fgf` field: GF(2) as `GF(2)[x]/(x+1)`.
///
/// This is the presentation the `fgf` bit-domain kernels return from
/// [`fgf::ops::bits::dot_product`], so packed and typed seams of
/// [`BinaryCode`] agree by element identity, not by conversion. Degree one
/// carries no byte lane; elements are `0` and `1` only.
pub type Gf2 = FiniteField<2, 1, Polynomial<3>>;

/// Asserts a packed buffer holds at least `bit_count` live bits. Surplus
/// bytes and dirty padding beyond the count are ignored downstream.
fn check_packed_width(operation: &str, buffer: &[u8], bit_count: usize) {
    assert!(
        buffer.len() >= bits::bytes_for(bit_count),
        "{operation}: buffer holds {} bytes, expected at least {}",
        buffer.len(),
        bits::bytes_for(bit_count)
    );
}

/// The transposed bit matrix.
fn transpose_bits(matrix: &BitMatrix) -> Result<BitMatrix, CodeError> {
    let mut out = BitMatrix::zeros(matrix.cols(), matrix.rows()).map_err(CodeError::from)?;
    for row in 0..matrix.rows() {
        for col in 0..matrix.cols() {
            if matrix.get(row, col) {
                out.set(col, row, true);
            }
        }
    }
    Ok(out)
}

/// The bit matrix whose columns are those of `matrix` at `keep`, in order.
fn restrict_cols_bits(matrix: &BitMatrix, keep: &[usize]) -> Result<BitMatrix, CodeError> {
    let mut out = BitMatrix::zeros(matrix.rows(), keep.len()).map_err(CodeError::from)?;
    for (new_col, &old_col) in keep.iter().enumerate() {
        for row in 0..matrix.rows() {
            if matrix.get(row, old_col) {
                out.set(row, new_col, true);
            }
        }
    }
    Ok(out)
}

/// XORs one source row into one destination row, bit by bit.
///
/// The bit domain deliberately exposes no mutable row access (padding stays
/// unreachable), so row accumulation goes through `get`/`set`, which cannot
/// address padding bits either.
fn xor_row_into(dst: &mut BitMatrix, dst_row: usize, src: &BitMatrix, src_row: usize) {
    for col in 0..dst.cols() {
        if src.get(src_row, col) {
            dst.set(dst_row, col, !dst.get(dst_row, col));
        }
    }
}

/// Accumulates `factor_rows · basis` row by row into `out`: each output row
/// is the XOR of the basis rows selected by its factor row. Used wherever
/// the dense domain would call a matrix product.
fn multiply_rows(out: &mut BitMatrix, factor_rows: &BitMatrix, width: usize, basis: &BitMatrix) {
    debug_assert_eq!(factor_rows.cols(), basis.rows());
    debug_assert_eq!(out.cols(), width);
    for row in 0..factor_rows.rows() {
        for src in 0..basis.rows() {
            if factor_rows.get(row, src) {
                xor_row_into(out, row, basis, src);
            }
        }
    }
}

/// An independent row basis (exactly `k = dimension` rows) spanning the
/// code, with the same endpoint conventions as the dense module.
fn independent_basis(code: &BinaryCode) -> Result<BitMatrix, CodeError> {
    match &code.kind {
        Kind::Zero => BitMatrix::zeros(0, code.n).map_err(CodeError::from),
        Kind::Full => BitMatrix::identity(code.n).map_err(CodeError::from),
        Kind::Generator(generator, ple, _) => {
            let rank = ple.rank();
            if rank == generator.rows() {
                return Ok(generator.clone());
            }
            let mut echelon =
                BitMatrix::zeros(generator.rows(), generator.cols()).map_err(CodeError::from)?;
            ple.rref_into(&mut echelon);
            let mut basis = BitMatrix::zeros(rank, generator.cols()).map_err(CodeError::from)?;
            for row in 0..rank {
                basis_copy_row(&mut basis, row, &echelon, row);
            }
            Ok(basis)
        }
        Kind::Check(_, ple) => {
            let Some(ple) = ple else {
                return BitMatrix::zeros(0, code.n).map_err(CodeError::from);
            };
            let rank = ple.rank();
            let dimension = code.n - rank;
            if dimension == 0 {
                return BitMatrix::zeros(0, code.n).map_err(CodeError::from);
            }
            if rank == 0 {
                return BitMatrix::identity(code.n).map_err(CodeError::from);
            }
            let mut kernel = BitMatrix::zeros(code.n, dimension).map_err(CodeError::from)?;
            ple.right_kernel_into(&mut kernel);
            transpose_bits(&kernel)
        }
    }
}

/// Copies one whole logical row between bit matrices of equal column count.
fn basis_copy_row(dst: &mut BitMatrix, dst_row: usize, src: &BitMatrix, src_row: usize) {
    debug_assert_eq!(dst.cols(), src.cols());
    for col in 0..src.cols() {
        dst.set(dst_row, col, src.get(src_row, col));
    }
}

/// Generator endpoints use tags. Check presentations retain all rows at
/// every rank/length, with a cached decomposition only for nonempty geometry.
#[derive(Clone, Debug)]
enum Kind {
    /// The zero code `{0}`; no matrices.
    Zero,
    /// The full ambient space `F^n`; no matrices.
    Full,
    /// A row-space presentation; stored rows may be dependent.
    Generator(BitMatrix, Ple, Arc<()>),
    /// A kernel presentation; the stored check count need not be `n - k`.
    Check(BitMatrix, Option<Ple>),
}

/// A GF(2) linear code backed by [`BitMatrix`] with native bit-domain
/// elimination and one cached decomposition.
///
/// See the module documentation for the packed/typed seam policy and the
/// shared presentation, caching, endpoint, and ordering conventions.
#[derive(Clone, Debug)]
pub struct BinaryCode {
    n: usize,
    kind: Kind,
}

impl BinaryCode {
    /// Prepare shape-bound scratch shared by packed and typed queries.
    ///
    /// # Errors
    ///
    /// Currently infallible; derived-plan capacity failures occur on first use.
    pub fn workspace(&self) -> Result<BinaryWorkspace, CodeError> {
        let mut workspace = BinaryWorkspace::default();
        workspace.check(self);
        workspace.bind(self)?;
        Ok(workspace)
    }

    /// Interprets `generator` as a spanning set: the code is its row space.
    ///
    /// Dependent rows are a valid presentation; degenerate spans normalize
    /// into the explicit endpoint states exactly as in the dense module.
    ///
    /// # Errors
    ///
    /// Currently never: the spanning-set interpretation accepts every
    /// matrix shape, following the lower layers' documented allocator
    /// policy. The fallible shape keeps the checked-construction surface
    /// symmetric with [`from_pair`](Self::from_pair).
    pub fn from_generator(generator: BitMatrix) -> Result<Self, CodeError> {
        let length = generator.cols();
        Ok(Self::finish_generator(generator, length))
    }

    /// Interprets `checks` as defining the code by `H·cᵀ = 0` over GF(2),
    /// retaining the supplied check order and any redundancy for syndrome
    /// queries. The dimension is `n - rank(H)`.
    ///
    /// # Errors
    ///
    /// Currently never, for the same reason as
    /// [`from_generator`](Self::from_generator).
    pub fn from_parity_check(checks: BitMatrix) -> Result<Self, CodeError> {
        let length = checks.cols();
        if checks.rows() == 0 {
            return Ok(Self {
                n: length,
                kind: Kind::Full,
            });
        }
        let decomposed = (length != 0).then(|| {
            let mut scratch = PleScratch::new();
            Ple::decompose(checks.clone(), &mut scratch)
        });
        Ok(Self {
            n: length,
            kind: Kind::Check(checks, decomposed),
        })
    }

    /// Validates and combines a generator/check pair over GF(2).
    ///
    /// Validation order: matching widths, orthogonality via the packed
    /// parity kernel (`G·Hᵀ = 0`, reported at the first violating entry),
    /// then `rank(G) + rank(H) = n`. The result retains the generator
    /// presentation.
    ///
    /// # Errors
    ///
    /// - [`CodeError::WidthMismatch`] when the column counts differ.
    /// - [`CodeError::NotOrthogonal`] at the first violating `(row, col)`.
    /// - [`CodeError::RankSumMismatch`] when the ranks do not sum to the
    ///   shared length.
    pub fn from_pair(generator: BitMatrix, checks: BitMatrix) -> Result<Self, CodeError> {
        if generator.cols() != checks.cols() {
            return Err(CodeError::WidthMismatch {
                generator_cols: generator.cols(),
                check_cols: checks.cols(),
            });
        }
        let length = generator.cols();
        for gen_row in 0..generator.rows() {
            for chk_row in 0..checks.rows() {
                if bits::dot_product(generator.row(gen_row), checks.row(chk_row), length).is_one() {
                    return Err(CodeError::NotOrthogonal {
                        row: gen_row,
                        col: chk_row,
                    });
                }
            }
        }
        // Ranks without touching zero-sized geometry.
        let generator_decomposed = if generator.rows() == 0 || length == 0 {
            None
        } else {
            let mut scratch = PleScratch::new();
            Some(Ple::decompose(generator.clone(), &mut scratch))
        };
        let check_rank = if checks.rows() == 0 || length == 0 {
            0
        } else {
            let mut scratch = PleScratch::new();
            Ple::decompose(checks, &mut scratch).rank()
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
    fn finish_generator(generator: BitMatrix, length: usize) -> Self {
        if generator.rows() == 0 || length == 0 {
            return Self {
                n: length,
                kind: Kind::Zero,
            };
        }
        let mut scratch = PleScratch::new();
        let decomposed = Ple::decompose(generator.clone(), &mut scratch);
        Self::normalize_generator(generator, decomposed, length)
    }

    /// Splits a validated decomposition into the stored state.
    fn normalize_generator(generator: BitMatrix, decomposed: Ple, length: usize) -> Self {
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

    /// Materializes a row-generator matrix for this code, with the same
    /// presentation-faithful / canonical-derived policy and costs as
    /// [`DenseCode::generator`](super::DenseCode::generator).
    ///
    /// # Errors
    ///
    /// [`CodeError::Capacity`] when the derived geometry cannot be
    /// represented.
    pub fn generator(&self) -> Result<BitMatrix, CodeError> {
        match &self.kind {
            Kind::Zero => BitMatrix::zeros(0, self.n).map_err(CodeError::from),
            Kind::Full => BitMatrix::identity(self.n).map_err(CodeError::from),
            Kind::Generator(generator, _, _) => Ok(generator.clone()),
            Kind::Check(_, ple) => {
                let Some(ple) = ple else {
                    return BitMatrix::zeros(0, self.n).map_err(CodeError::from);
                };
                let rank = ple.rank();
                let dimension = self.n - rank;
                if dimension == 0 {
                    return BitMatrix::zeros(0, self.n).map_err(CodeError::from);
                }
                if rank == 0 {
                    return BitMatrix::identity(self.n).map_err(CodeError::from);
                }
                let mut kernel = BitMatrix::zeros(self.n, dimension).map_err(CodeError::from)?;
                ple.right_kernel_into(&mut kernel);
                transpose_bits(&kernel)
            }
        }
    }

    /// Materializes a parity-check matrix for this code, preserving the
    /// supplied check order and redundancy for check-presented codes, with
    /// the same policy and costs as [`DenseCode::parity_check`](super::DenseCode::parity_check).
    ///
    /// # Errors
    ///
    /// [`CodeError::Capacity`] when the derived geometry cannot be
    /// represented.
    pub fn parity_check(&self) -> Result<BitMatrix, CodeError> {
        match &self.kind {
            Kind::Zero => BitMatrix::identity(self.n).map_err(CodeError::from),
            Kind::Full => BitMatrix::zeros(0, self.n).map_err(CodeError::from),
            Kind::Generator(_, ple, _) => {
                let rank = ple.rank();
                let mut kernel =
                    BitMatrix::zeros(self.n, self.n - rank).map_err(CodeError::from)?;
                ple.right_kernel_into(&mut kernel);
                transpose_bits(&kernel)
            }
            Kind::Check(checks, _) => Ok(checks.clone()),
        }
    }

    /// The default information coordinates, in ascending order, under the
    /// same documented convention as
    /// [`DenseCode::default_information_set`](super::DenseCode::default_information_set).
    #[must_use]
    pub fn default_information_set(&self) -> Vec<usize> {
        match &self.kind {
            Kind::Zero => Vec::new(),
            Kind::Full => (0..self.n).collect(),
            Kind::Generator(_, ple, _) => ple.col_rank_profile().to_vec(),
            Kind::Check(_, ple) => {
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
    /// coordinates, with the same contract, ordering guarantee, and
    /// data-dependent failure as
    /// [`DenseCode::systematic`](super::DenseCode::systematic).
    ///
    /// The bit domain exposes no matrix product, so preparation accumulates
    /// `G_I⁻¹·G` row by row through XOR steps; the cost is documented there
    /// and here as one small elimination, one inversion, and the
    /// accumulation per plan.
    ///
    /// # Errors
    ///
    /// - [`CodeError::NotInformationSet`] for a singular restricted
    ///   generator.
    /// - [`CodeError::Capacity`] for unrepresentable plan geometry.
    ///
    /// # Panics
    ///
    /// Panics on wrong information-set length or repeated/out-of-range
    /// coordinates.
    pub fn systematic<'a>(
        &'a self,
        information: &[usize],
    ) -> Result<BinarySystematicEncoder<'a>, CodeError> {
        let dimension = self.dimension();
        assert_eq!(
            information.len(),
            dimension,
            "BinaryCode::systematic: information set has {} coordinates, expected exactly the dimension {}",
            information.len(),
            dimension
        );
        validate_coordinates("BinaryCode::systematic", information, self.n);
        if dimension == 0 {
            return Ok(BinarySystematicEncoder {
                code: self,
                info: Vec::new(),
                transform: BitMatrix::zeros(0, self.n).map_err(CodeError::from)?,
            });
        }
        let basis = if matches!(self.kind, Kind::Full) {
            BitMatrix::identity(self.n).map_err(CodeError::from)?
        } else {
            independent_basis(self)?
        };
        let restricted = restrict_cols_bits(&basis, information)?;
        let mut scratch = PleScratch::new();
        let decomposed = Ple::decompose(restricted, &mut scratch);
        let mut inverse = BitMatrix::zeros(dimension, dimension).map_err(CodeError::from)?;
        if decomposed.inverse_into(&mut inverse).is_err() {
            return Err(CodeError::NotInformationSet);
        }
        let mut transform = BitMatrix::zeros(dimension, self.n).map_err(CodeError::from)?;
        multiply_rows(&mut transform, &inverse, self.n, &basis);
        Ok(BinarySystematicEncoder {
            code: self,
            info: information.to_vec(),
            transform,
        })
    }

    /// The dual code `C⊥`, with the same length and the same endpoint and
    /// derivation policy as [`DenseCode::dual`](super::DenseCode::dual).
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
                let mut kernel =
                    BitMatrix::zeros(self.n, self.n - rank).map_err(CodeError::from)?;
                ple.right_kernel_into(&mut kernel);
                let dual_generator = transpose_bits(&kernel)?;
                Self::from_generator(dual_generator)
            }
            Kind::Check(checks, _) => Self::from_generator(checks.clone()),
        }
    }

    /// Punctures at the caller's ordered selection, dropping the dimension
    /// when the projection does, and returning the actual resulting state.
    /// See [`DenseCode::puncture`](super::DenseCode::puncture) for the full
    /// contract; the bit path restricts packed columns natively.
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
        validate_coordinates("BinaryCode::puncture", keep, self.n);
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
                let punctured = restrict_cols_bits(generator, keep)?;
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
                let punctured = restrict_cols_bits(&basis, keep)?;
                Ok((Self::finish_generator(punctured, new_length), map))
            }
        }
    }

    /// Shortens at the selected coordinates by solving for the surviving
    /// message subspace through the bit-domain right kernel, then removing
    /// them. Not puncturing. See
    /// [`DenseCode::shorten`](super::DenseCode::shorten) for the full
    /// contract.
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
        validate_coordinates("BinaryCode::shorten", removed, self.n);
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
        let constrained = restrict_cols_bits(&basis, removed)?;
        let transposed = transpose_bits(&constrained)?;
        let mut scratch = PleScratch::new();
        let decomposed = Ple::decompose(transposed, &mut scratch);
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
        let mut kernel = BitMatrix::zeros(dimension, free).map_err(CodeError::from)?;
        decomposed.right_kernel_into(&mut kernel);
        let message_basis = transpose_bits(&kernel)?;
        let mut product = BitMatrix::zeros(free, self.n).map_err(CodeError::from)?;
        multiply_rows(&mut product, &message_basis, self.n, &basis);
        let mut is_removed = vec![false; self.n];
        for &coordinate in removed {
            is_removed[coordinate] = true;
        }
        let retained: Vec<usize> = (0..self.n)
            .filter(|coordinate| !is_removed[*coordinate])
            .collect();
        let shortened = restrict_cols_bits(&product, &retained)?;
        Ok((Self::finish_generator(shortened, new_length), map))
    }

    /// Permutes coordinates according to the bijection `new_to_old`, with
    /// unchanged rank and dimension. See
    /// [`DenseCode::permute`](super::DenseCode::permute) for the contract.
    ///
    /// # Panics
    ///
    /// Panics unless `new_to_old` is a validated bijection on the full
    /// length.
    #[must_use]
    pub fn permute(&self, new_to_old: &[usize]) -> (Self, CoordinateMap) {
        let map = CoordinateMap::permute(new_to_old, self.n);
        let kind = match &self.kind {
            Kind::Zero => Kind::Zero,
            Kind::Full => Kind::Full,
            Kind::Generator(generator, _, _) => {
                let permuted = restrict_cols_bits(generator, new_to_old).expect(
                    "BinaryCode::permute: the permuted geometry equals the source geometry and must be representable",
                );
                let mut scratch = PleScratch::new();
                let decomposed = Ple::decompose(permuted.clone(), &mut scratch);
                Kind::Generator(permuted, decomposed, Arc::new(()))
            }
            Kind::Check(checks, _) => {
                let permuted = restrict_cols_bits(checks, new_to_old).expect(
                    "BinaryCode::permute: the permuted geometry equals the source geometry and must be representable",
                );
                let decomposed = (self.n != 0).then(|| {
                    let mut scratch = PleScratch::new();
                    Ple::decompose(permuted.clone(), &mut scratch)
                });
                Kind::Check(permuted, decomposed)
            }
        };
        (Self { n: self.n, kind }, map)
    }

    /// Packed fast-path membership: `word` is the LSB-first packed GF(2)
    /// word of `n` bits; bits past `n` in the final byte and any surplus
    /// bytes are ignored.
    ///
    /// # Errors
    ///
    /// Propagates binding/preparation capacity errors; membership itself
    /// never fails mathematically.
    ///
    /// # Panics
    ///
    /// Panics when the packed word buffer is shorter than `n` live bits.
    pub fn contains_packed(
        &self,
        word: &[u8],
        workspace: &mut BinaryWorkspace,
    ) -> Result<bool, CodeError> {
        check_packed_width("BinaryCode::contains_packed", word, self.n);
        let word = &word[..bits::bytes_for(self.n)];
        workspace.check(self);
        match &self.kind {
            Kind::Zero => Ok(bits::is_zero(word, self.n)),
            Kind::Full => Ok(true),
            Kind::Generator(..) => {
                workspace.bind(self)?;
                let checks = &workspace
                    .bound
                    .as_ref()
                    .expect("prepared checks")
                    .dual_checks;
                Ok((0..checks.rows())
                    .all(|row| bits::dot_product(checks.row(row), word, self.n).is_zero()))
            }
            Kind::Check(checks, _) => {
                for row in 0..checks.rows() {
                    if bits::dot_product(checks.row(row), word, self.n).is_one() {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
        }
    }

    /// Packed fast-path syndrome: writes the `check_count` syndrome bits,
    /// LSB-first, into the live region of `out`. Padding bits past the
    /// declared counts are ignored on input; surplus output bytes are left
    /// untouched; every live output bit is written explicitly, so prior
    /// contents never leak in.
    ///
    /// # Errors
    ///
    /// Propagates binding/preparation capacity errors.
    ///
    /// # Panics
    ///
    /// Panics when the packed word buffer is shorter than `n` live bits or
    /// the packed output buffer shorter than `check_count` live bits.
    pub fn syndrome_into_packed(
        &self,
        word: &[u8],
        out: &mut [u8],
        workspace: &mut BinaryWorkspace,
    ) -> Result<(), CodeError> {
        check_packed_width("BinaryCode::syndrome_into_packed", word, self.n);
        check_packed_width("BinaryCode::syndrome_into_packed", out, self.check_count());
        let word = &word[..bits::bytes_for(self.n)];
        workspace.check(self);
        match &self.kind {
            Kind::Zero => {
                bits::copy_range_into(out, self.n, 0..self.n, self.n, 0, word);
            }
            Kind::Full => {}
            Kind::Generator(..) => {
                workspace.bind(self)?;
                let bound_plan = workspace
                    .bound
                    .as_ref()
                    .expect("binding a generator code installs its plan");
                let checks = &bound_plan.dual_checks;
                write_packed_dots(checks, word, self.n, out);
            }
            Kind::Check(checks, _) => write_packed_dots(checks, word, self.n, out),
        }
        Ok(())
    }
}

/// Writes one packed parity bit per check-matrix row: `out` bit `r` is the
/// GF(2) inner product of row `r` with the packed word over `width` live
/// bits. Every live output bit is written; surplus bytes stay untouched.
fn write_packed_dots(checks: &BitMatrix, word: &[u8], width: usize, out: &mut [u8]) {
    for row in 0..checks.rows() {
        let set = bits::dot_product(checks.row(row), word, width).is_one();
        if set {
            out[row / 8] |= 1 << (row % 8);
        } else {
            out[row / 8] &= !(1 << (row % 8));
        }
    }
}

impl Code for BinaryCode {
    type Field = Gf2;

    fn length(&self) -> usize {
        self.n
    }
}

impl Dimension for BinaryCode {
    fn dimension(&self) -> usize {
        match &self.kind {
            Kind::Zero => 0,
            Kind::Full => self.n,
            Kind::Generator(_, ple, _) => ple.rank(),
            Kind::Check(_, ple) => self.n - ple.as_ref().map_or(0, Ple::rank),
        }
    }
}

impl Membership for BinaryCode {
    type Workspace = BinaryWorkspace;
    type Error = CodeError;

    fn membership_workspace(&self) -> Result<BinaryWorkspace, CodeError> {
        BinaryCode::workspace(self)
    }

    fn contains(
        &self,
        word: &[Symbol<Self>],
        workspace: &mut Self::Workspace,
    ) -> Result<bool, CodeError> {
        assert_eq!(
            word.len(),
            self.n,
            "BinaryCode::contains: word has length {}, expected {}",
            word.len(),
            self.n
        );
        workspace.check(self);
        match &self.kind {
            Kind::Zero => Ok(word.iter().all(|element| element.is_zero())),
            Kind::Full => Ok(true),
            Kind::Generator(..) => {
                workspace.bind(self)?;
                word_to_packed_into(word, &mut workspace.packed_word);
                let checks = &workspace
                    .bound
                    .as_ref()
                    .expect("prepared checks")
                    .dual_checks;
                Ok((0..checks.rows()).all(|row| {
                    bits::dot_product(checks.row(row), &workspace.packed_word, self.n).is_zero()
                }))
            }
            Kind::Check(checks, _) => {
                word_to_packed_into(word, &mut workspace.packed_word);
                for row in 0..checks.rows() {
                    if bits::dot_product(checks.row(row), &workspace.packed_word, self.n).is_one() {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
        }
    }
}

impl Syndrome for BinaryCode {
    type Workspace = BinaryWorkspace;
    type Error = CodeError;

    fn check_count(&self) -> usize {
        match &self.kind {
            Kind::Zero => self.n,
            Kind::Full => 0,
            Kind::Generator(_, ple, _) => self.n - ple.rank(),
            Kind::Check(checks, _) => checks.rows(),
        }
    }

    fn syndrome_workspace(&self) -> Result<BinaryWorkspace, CodeError> {
        BinaryCode::workspace(self)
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
            "BinaryCode::syndrome_into: word has length {}, expected {}",
            word.len(),
            self.n
        );
        assert_eq!(
            out.len(),
            self.check_count(),
            "BinaryCode::syndrome_into: output has length {}, expected the check count {}",
            out.len(),
            self.check_count()
        );
        workspace.check(self);
        match &self.kind {
            Kind::Zero => {
                out.copy_from_slice(word);
            }
            Kind::Full => {}
            Kind::Generator(..) => {
                workspace.bind(self)?;
                word_to_packed_into(word, &mut workspace.packed_word);
                let bound_plan = workspace
                    .bound
                    .as_ref()
                    .expect("binding a generator code installs its plan");
                let checks = &bound_plan.dual_checks;
                write_typed_dots(checks, &workspace.packed_word, self.n, out);
            }
            Kind::Check(checks, _) => {
                word_to_packed_into(word, &mut workspace.packed_word);
                write_typed_dots(checks, &workspace.packed_word, self.n, out);
            }
        }
        Ok(())
    }
}

/// Writes one syndrome entry per check row using the SIMD bit dot-product
/// kernel. `out.len()` must equal `checks.rows()`.
fn write_typed_dots(checks: &BitMatrix, packed_word: &[u8], width: usize, out: &mut [Elem<Gf2>]) {
    debug_assert_eq!(out.len(), checks.rows());
    for (row, output) in out.iter_mut().enumerate() {
        *output = bits::dot_product(checks.row(row), packed_word, width);
    }
}

/// Converts typed GF(2) words to the packed LSB-first layout, one bit per
/// element, tail-padded with zeros, writing into the caller-supplied buffer.
///
/// Surplus bytes past the written region are left untouched.
///
/// # Panics
///
/// Panics when `out` is shorter than `word.len()` live bits.
pub fn word_to_packed_into(word: &[Elem<Gf2>], out: &mut [u8]) {
    check_packed_width("word_to_packed_into", out, word.len());
    let live = bits::bytes_for(word.len());
    out[..live].fill(0);
    for (position, element) in word.iter().enumerate() {
        if !element.is_zero() {
            out[position / 8] |= 1 << (position % 8);
        }
    }
}

/// Converts typed GF(2) words to the packed LSB-first layout, one bit per
/// element, tail-padded with zeros.
///
/// Nonzero elements become one bits; the field has only `0` and `1`.
#[must_use]
pub fn word_to_packed(word: &[Elem<Gf2>]) -> Vec<u8> {
    let mut packed = vec![0u8; bits::bytes_for(word.len())];
    word_to_packed_into(word, &mut packed);
    packed
}

/// Converts a packed LSB-first buffer to typed GF(2) words, writing exactly
/// `out.len()` elements. Dirty padding and surplus bytes change nothing.
///
/// # Panics
///
/// Panics when `packed` is shorter than `out.len()` live bits.
pub fn packed_to_word_into(packed: &[u8], out: &mut [Elem<Gf2>]) {
    check_packed_width("packed_to_word_into", packed, out.len());
    for (position, slot) in out.iter_mut().enumerate() {
        *slot = if packed[position / 8] & (1 << (position % 8)) != 0 {
            Elem::<Gf2>::ONE
        } else {
            Elem::<Gf2>::ZERO
        };
    }
}

/// Converts a packed LSB-first buffer to typed GF(2) words, reading exactly
/// `len` live bits. Dirty padding and surplus bytes change nothing.
///
/// # Panics
///
/// Panics when the buffer is shorter than `len` live bits.
#[must_use]
pub fn packed_to_word(packed: &[u8], len: usize) -> Vec<Elem<Gf2>> {
    let mut word = vec![Elem::<Gf2>::ZERO; len];
    packed_to_word_into(packed, &mut word);
    word
}

/// Shape-bound scratch with an immutable derived check plan cached on demand.
/// Ref-counted source identity makes cross-plan reuse safe without matrix copies.
///
/// [`Default::default`] creates an unbound workspace that latches onto the
/// `(length, dimension)` geometry of the first code it is used with; subsequent
/// calls with a different geometry panic.
#[derive(Default, Debug)]
pub struct BinaryWorkspace {
    geometry: Option<(usize, usize)>,
    packed_word: Vec<u8>,
    bound: Option<Bound>,
}

#[derive(Debug)]
struct Bound {
    identity: Arc<()>,
    dual_checks: BitMatrix,
}

impl BinaryWorkspace {
    fn check(&mut self, code: &BinaryCode) {
        let shape = (code.length(), code.dimension());
        if let Some(expected) = self.geometry {
            assert_eq!(expected, shape, "BinaryWorkspace: incompatible geometry");
        } else {
            self.geometry = Some(shape);
            self.packed_word.resize(bits::bytes_for(code.length()), 0);
        }
    }
    fn bind(&mut self, code: &BinaryCode) -> Result<(), CodeError> {
        let Kind::Generator(_, ple, identity) = &code.kind else {
            return Ok(());
        };
        if self
            .bound
            .as_ref()
            .is_some_and(|bound| Arc::ptr_eq(&bound.identity, identity))
        {
            return Ok(());
        }
        let mut kernel = BitMatrix::zeros(code.n, code.n - ple.rank()).map_err(CodeError::from)?;
        ple.right_kernel_into(&mut kernel);
        self.bound = Some(Bound {
            identity: identity.clone(),
            dual_checks: transpose_bits(&kernel)?,
        });
        Ok(())
    }
}

/// Reusable scratch for zero-allocation steady-state SIMD encoding via
/// [`BinarySystematicEncoder`].
#[derive(Debug)]
pub struct BinaryEncodeWorkspace {
    geometry: (usize, usize),
    packed_message: Vec<u8>,
    packed_out: Vec<u8>,
}

impl BinaryEncodeWorkspace {
    fn new(code: &BinaryCode) -> Self {
        Self {
            geometry: (code.length(), code.dimension()),
            packed_message: vec![0u8; bits::bytes_for(code.dimension())],
            packed_out: vec![0u8; bits::bytes_for(code.length())],
        }
    }

    fn check(&self, code: &BinaryCode) {
        let shape = (code.length(), code.dimension());
        assert_eq!(
            self.geometry, shape,
            "BinaryEncodeWorkspace: incompatible geometry"
        );
    }
}

/// A kept systematic encoder plan for one [`BinaryCode`]: the requested
/// information order plus the packed transform `G_I⁻¹·G`.
///
/// Both typed and packed encoding XOR selected transform rows in batches of
/// up to 64 through [`fgf::ops::bits::xor_gather`]. Plans borrow their code
/// and own their transform.
#[derive(Clone, Debug)]
pub struct BinarySystematicEncoder<'a> {
    code: &'a BinaryCode,
    info: Vec<usize>,
    transform: BitMatrix,
}

impl BinarySystematicEncoder<'_> {
    /// The requested information coordinates, in the preserved order.
    #[must_use]
    pub fn information_set(&self) -> &[usize] {
        &self.info
    }

    /// Extracts the message from a codeword by gathering the information
    /// coordinates: `out[j] = word[information[j]]`.
    ///
    /// # Panics
    ///
    /// Panics when `word.len()` differs from the code length or `out.len()`
    /// from the information-set size.
    pub fn extract_into(&self, word: &[Elem<Gf2>], out: &mut [Elem<Gf2>]) {
        assert_eq!(
            word.len(),
            self.code.length(),
            "BinarySystematicEncoder::extract_into: word has length {}, expected the code length {}",
            word.len(),
            self.code.length()
        );
        assert_eq!(
            out.len(),
            self.info.len(),
            "BinarySystematicEncoder::extract_into: output has length {}, expected the information-set size {}",
            out.len(),
            self.info.len()
        );
        for (slot, &coordinate) in out.iter_mut().zip(&self.info) {
            *slot = word[coordinate];
        }
    }

    /// Packed fast-path encoding: `message` is the LSB-first packed message
    /// of `k = information-set size` bits and the reconstructed codeword
    /// bits are XOR-accumulated into the live region of `out`. Message
    /// padding past `k` bits is ignored; surplus output bytes are left
    /// untouched; every live output byte is written.
    ///
    /// # Panics
    ///
    /// Panics when either buffer is shorter than its live-bit requirement.
    pub fn encode_into_packed(&self, message: &[u8], out: &mut [u8]) {
        let rows = self.transform.rows();
        check_packed_width("BinarySystematicEncoder::encode_into_packed", message, rows);
        let live = self.transform.row_bytes();
        check_packed_width("BinarySystematicEncoder::encode_into_packed", out, live * 8);
        out[..live].fill(0);
        if live == 0 || rows == 0 {
            return;
        }
        let mut chunk = [&[][..]; 64];
        let mut base = 0;
        while base < rows {
            let count = (rows - base).min(64);
            let mut selector = 0_u64;
            for (offset, slot) in chunk.iter_mut().enumerate().take(count) {
                let pos = base + offset;
                if message[pos / 8] & (1 << (pos % 8)) != 0 {
                    selector |= 1_u64 << offset;
                }
                *slot = self.transform.row(pos);
            }
            if selector != 0 {
                bits::xor_gather(&mut out[..live], self.code.n, selector, &chunk[..count]);
            }
            base += count;
        }
    }
}

impl Encoder for BinarySystematicEncoder<'_> {
    type Code = BinaryCode;
    type Workspace = BinaryEncodeWorkspace;
    type Error = Infallible;

    fn code(&self) -> &Self::Code {
        self.code
    }

    fn encoder_workspace(&self) -> Result<BinaryEncodeWorkspace, Infallible> {
        Ok(BinaryEncodeWorkspace::new(self.code))
    }

    fn encode_into(
        &self,
        message: &[Symbol<Self::Code>],
        out: &mut [Symbol<Self::Code>],
        workspace: &mut BinaryEncodeWorkspace,
    ) -> Result<(), Infallible> {
        assert_eq!(
            message.len(),
            self.info.len(),
            "BinarySystematicEncoder::encode_into: message has length {}, expected the information-set size {}",
            message.len(),
            self.info.len()
        );
        assert_eq!(
            out.len(),
            self.code.length(),
            "BinarySystematicEncoder::encode_into: output has length {}, expected the code length {}",
            out.len(),
            self.code.length()
        );
        workspace.check(self.code);
        word_to_packed_into(message, &mut workspace.packed_message);
        self.encode_into_packed(&workspace.packed_message, &mut workspace.packed_out);
        packed_to_word_into(&workspace.packed_out, out);
        Ok(())
    }
}
