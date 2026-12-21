# Benchmarks

Public API benchmark record. Doc comments state the decision and the
mechanism, then point at this file. This crate owns no kernels; its hot paths
compose `fgf` packed-buffer operations and `gfm` decompositions. Rows below
come from native, pinned, exclusive-lock, interleaved Criterion sessions.

## How to Read These Results

- Host order: `Willow Cove / Golden Cove` (`-` means not measured).
- Direction: lower `ns/op` is better.
- Units appear in column headers only; cells report the median of five
  per-round Criterion medians (`median.point_estimate`).
- Workload: `benches/matrix.rs` (`--all-features --bench matrix`), pairing
  each `fgf::ops`-composed path against the inline scalar baseline loop in
  the same binary.

## Hosts & Provenance

| Host | Microarchitecture | CPU Model | Native Tier | Core | OS | Rust | Revision |
| --- | --- | --- | --- | ---: | --- | --- | --- |
| Willow Cove | Willow Cove (`x86_64`) | 11th Gen Intel(R) Core(TM) i5-1135G7 | `v4x` | `3` | Linux 7.2.7-arch1-1 | `rustc 1.100.1` | `linear-code 0.2.0` (#7) |
| Golden Cove | Golden Cove (`x86_64`) | 12th Gen Intel(R) Core(TM) i7-12700K | `v3_gfni_crypto` | `8` | Linux 7.2.6-1-cachyos | `rustc 1.100.1` | `linear-code 0.2.0` (#7) |

## Results (Native Best Tier)

### `dense_gf256_255_223` — `DenseCode` over GF(2^8), `[255, 223]`

| Operation | Variant | Willow Cove / Golden Cove (`ns/op`) |
| --- | --- | ---: |
| `encode` | Scalar baseline | `139818.2 / 67846.7` |
| `encode` | Typed (`encode_into`) | `2858.3 / 460.1` |
| `encode` | Packed (`encode_packed_into`) | `6557.7 / 510.9` |
| `syndrome` | Scalar baseline | `27476.3 / 14425.4` |
| `syndrome` | Typed (`syndrome_into`) | `3649.2 / 489.5` |
| `syndrome` | Packed (`syndrome_into_packed`) | `3326.4 / 596.7` |
| `contains` | Packed (`contains_packed`) | `3867.5 / 602.7` |
| `extract` | Control (`extract_into`) | `114.9 / 101.7`¹ |

### `binary_gf2_1024_512` — `BinaryCode` over GF(2), `[1024, 512]`

| Operation | Variant | Willow Cove / Golden Cove (`ns/op`) |
| --- | --- | ---: |
| `encode` | Scalar baseline | `929402.5 / 533644.1` |
| `encode` | Typed (`encode_into`) | `4602.6 / 2380.1` |
| `encode` | Packed (`encode_into_packed`) | `3302.7 / 1611.5` |
| `syndrome` | Scalar baseline | `2969810.1 / 1635304.6` |
| `syndrome` | Typed (`syndrome_into`) | `7698.7 / 3656.7` |
| `syndrome` | Packed (`syndrome_into_packed`) | `7073.9 / 3411.1` |
| `contains` | Packed (`contains_packed`) | `6699.8 / 3126.0` |

## Unstable Cells

| Group | Case | Host | Note |
| --- | --- | --- | --- |
| `dense_gf256_255_223` | `control_extract_into` (¹) | Golden Cove | Bimodal per-round median distribution on unchanged control (`61.4`, `61.3`, `101.7`, `101.7`, `101.9` ns/op). |

## Competitors

No competitor panel is wired. Candidate dev-only, non-copyleft baselines for
encode and syndrome over the same geometries: `reed-solomon-erasure` and
`reed-solomon-simd` for GF(2^8) generator encoding, and direct `gfm` dense
and bit-packed products as the in-ecosystem control.

## Caveats & Measurement Details

- Build: `--all-features`, no custom `RUSTFLAGS`, resolved `fgf 4.5.0` and
  `gfm 2.2.3`. Backend tiers (`v4x` on Willow Cove, `v3_gfni_crypto` on Golden
  Cove) were verified fail-closed via `LINEAR_CODE_REQUIRE_TIER` against
  `tests/backend.rs` before timing.
- Execution: paired 5-round interleaved AB/BA sessions against `0.2.0`
  baseline under exclusive benchmark lock, pinned to `ETALE_CORE`,
  `RAYON_NUM_THREADS=1`, `setarch -R`, `--warm-up-time 1 --measurement-time 1`,
  `--noplot`.
- Coverage gap: `benches/matrix.rs` covers `[255, 223]` dense (`k <= 256`) and
  `[1024, 512]` binary encoding/syndrome/membership; it does not currently
  benchmark `k > 256` dense chunked encoding, `BinaryCode` `multiply_rows`
  preparation, or `DenseCode::from_pair`.
- Unchanged-path variance: cross-binary placement effects produced small
  opposite-sign shifts on untouched paths (`dense_gf256_255_223`
  `encode_typed_simd` and scalar baselines) and the bimodal Golden Cove flip
  on `control_extract_into` listed under **Unstable Cells**.

## Reproduction

From the crate root (with an exclusive benchmark lock and `ETALE_CORE` set to
the isolated core ID):

```sh
export RAYON_NUM_THREADS=1
for run in 1 2 3 4 5; do
    setarch -R taskset -c "$ETALE_CORE" cargo bench --all-features --bench matrix -- \
        --noplot --warm-up-time 1 --measurement-time 1 --save-baseline "public-r${run}"
done
```

`just bench save` and `just bench compare` wrap the same pinned invocation
for a before/after pair. Values use Criterion's `median.point_estimate` from
`target/criterion/**/<baseline>/estimates.json`.
