# Benchmarks

Public API benchmark record. Doc comments state the decision and the
mechanism, then point at this file. No measurements are published yet: this
crate owns no kernels, and its hot paths compose `fgf` packed-buffer
operations and `gfm` decompositions. Rows are added here only from native,
pinned, interleaved runs.

Benchmark hygiene: interleave base and new in one session and keep an
unchanged control. Benchmarks are not CI correctness checks.

## Environment

Each published table names the host by microarchitecture and CPU model, the
OS and kernel, the Rust toolchain, the pinned core, the crate commit, and the
resolved `fgf` backend tier for each field.

| Setting | Value |
| --- | --- |
| Build | `--all-features`, no custom `RUSTFLAGS` |
| Execution | one process pinned to `ETALE_CORE` under the benchmark lock |
| Aggregation | median of per-run Criterion medians across interleaved runs |
| Correctness | `just test` passes on the host before timing |

## Bench targets

`benches/matrix.rs` (`--bench matrix`, needs the `matrix` feature) pairs each
SIMD-composed path with the original scalar loop it replaced, in the same
session:

| Group | Code | Cases |
| --- | --- | --- |
| `dense_gf256_255_223` | `DenseCode` over GF(2^8), `[255, 223]` | `encode`, `syndrome` (scalar baseline, typed, packed), `contains_packed_simd`, `control_extract_into` |
| `binary_gf2_1024_512` | `BinaryCode` over GF(2), `[1024, 512]` | `encode`, `syndrome` (scalar baseline, typed, packed), `contains_packed_simd` |

## Competitors

No competitor panel is wired. Candidate dev-only, non-copyleft baselines for
encode and syndrome over the same geometries: `reed-solomon-erasure` and
`reed-solomon-simd` for GF(2^8) generator encoding, and the `gfm` dense and
bit-packed products called directly as the in-ecosystem control.

## Reproduction

From the crate root (with an exclusive benchmark lock and `ETALE_CORE` set to
the isolated core ID):

```sh
export RAYON_NUM_THREADS=1
for run in 1 2 3 4 5; do
    taskset -c "$ETALE_CORE" cargo bench --all-features --bench matrix -- \
        --noplot --save-baseline "public-r${run}"
done
```

`just bench save` and `just bench compare` wrap the same pinned invocation
for a before/after pair. Values use Criterion's `median.point_estimate` from
`target/criterion/**/<baseline>/estimates.json`.
