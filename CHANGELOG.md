# Changelog

Notable changes follow [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.2.0] - 2026-12-14

### Changed

- Renamed and promoted `matrix::Gf2` to `code::Gf1` (`FiniteField<2, 1, Polynomial<3>>`)
  to match `fgf`'s binary-degree naming convention and expose the canonical degree-one
  binary field without requiring the `matrix` feature.
- Updated exact dependency pins to `fgf = "=4.5.0"` and optional `gfm = "=2.2.3"`.
- Refined the planned soft-decoder interface notes in `decode` (`SoftOutcome`,
  borrowed observation views, and native soft erasures).

## [0.1.0] - 2026-12-10

### Added

- Capability interfaces over `fgf` fields: `code::Code`, `code::Dimension`,
  `code::Membership`, `code::Syndrome`, and `code::Encoder`, all unsealed and
  intentionally implementable by downstream code families; the `Symbol<C>`
  element alias.
- Explicit endpoint states `code::ZeroCode` and `code::FullCode` (every
  length including zero) with structural membership, syndrome, and encoder
  capabilities, and `code::Closure` collecting a family member with the two
  endpoint states, transferring capabilities when the family member has
  them.
- Hard decoder calling conventions `decode::ErasureDecoder` and
  `decode::UniqueDecoder`: `Code`-only (no dimension requirement),
  unordered erasure sets with structural misuse panics, owned reports,
  output preservation on failure, and no shipped decoding algorithm. The
  list/soft designs are documented in the module as planned additive
  surface.
- `operations::CoordinateMap`: validated retained-coordinate mappings with
  the `new`/`identity`/`puncture`/`shorten`/`permute` constructors and
  field-independent gather/scatter transfers.
- `error::CodeError`: width mismatch, orthogonality, rank-sum, capacity,
  and not-an-information-set outcomes for checked construction and plan
  preparation.
- `matrix` feature (default-on, activates `gfm =2.2.1`): `DenseCode` over
  every `fgf::FieldBuffer` field and `BinaryCode` over GF(2) with native
  bit-domain elimination, both with cached single decompositions, exact
  dimension, prepared-workspace membership/syndrome (geometry-reusable
  across same-geometry plans), explicit generator/check materialization,
  documented default information sets, systematic encoder plans with
  extraction, duality, coordinate permutation, puncturing, and shortening
  with endpoint normalization. `BinaryCode` exposes the typed GF(2) seam
  (`matrix::Gf2`) and explicitly named packed entry points.
- Sparse-consumer example (`examples/sparse_membership.rs`) proving
  membership needs neither an exact dimension nor a matrix; bounded
  enumeration-oracle test suites for presentations, encoding, the packed
  domain, generic operations, and the feature-independent interface
  contracts.
