//! Paired benchmarks for `linear-code`'s `DenseCode` and `BinaryCode`
//! hot paths: SIMD-composed `fgf::ops` paths interleaved in the same session
//! with the original scalar baseline loops (`B1`).

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use fgf::{
    Elem, FieldBuffer, FiniteField,
    binary::{Polynomial, RS},
    ops,
};
use gfm::bits::BitMatrix;
use gfm::dense::Matrix;
use linear_code::code::{Encoder, Syndrome};
use linear_code::matrix::{BinaryCode, DenseCode, Gf2, word_to_packed};

type Gf256 = FiniteField<2, 8, Polynomial<RS>>;

fn sample_dense_generator(k: usize, n: usize) -> Matrix<Gf256> {
    let mut g = Matrix::<Gf256>::zeros(k, n).unwrap();
    for r in 0..k {
        g.set(r, r, Elem::<Gf256>::ONE);
        for c in k..n {
            let v = ((r * 31 + c * 17 + 1) % 255 + 1) as u8;
            g.set(r, c, Elem::<Gf256>::from_raw(v));
        }
    }
    g
}

fn sample_binary_generator(k: usize, n: usize) -> BitMatrix {
    let mut g = BitMatrix::zeros(k, n).unwrap();
    for r in 0..k {
        g.set(r, r, true);
        for c in k..n {
            if (r.wrapping_mul(13) ^ c.wrapping_mul(7) ^ (r + c)) % 3 == 0 {
                g.set(r, c, true);
            }
        }
    }
    g
}

fn scalar_dense_encode(
    transform: &Matrix<Gf256>,
    message: &[Elem<Gf256>],
    out: &mut [Elem<Gf256>],
) {
    out.fill(Elem::<Gf256>::ZERO);
    for (row, &coeff) in message.iter().enumerate() {
        if coeff.is_zero() {
            continue;
        }
        for (col, slot) in out.iter_mut().enumerate() {
            *slot = slot.add(transform.get(row, col).mul(coeff));
        }
    }
}

fn scalar_dense_syndrome(checks: &Matrix<Gf256>, word: &[Elem<Gf256>], out: &mut [Elem<Gf256>]) {
    for (row, slot) in out.iter_mut().enumerate() {
        let mut acc = Elem::<Gf256>::ZERO;
        for (col, &val) in word.iter().enumerate() {
            acc = acc.add(checks.get(row, col).mul(val));
        }
        *slot = acc;
    }
}

fn scalar_binary_encode(transform: &BitMatrix, message: &[Elem<Gf2>], out: &mut [Elem<Gf2>]) {
    out.fill(Elem::<Gf2>::ZERO);
    for (row, &coeff) in message.iter().enumerate() {
        if coeff.is_zero() {
            continue;
        }
        for (col, slot) in out.iter_mut().enumerate() {
            if transform.get(row, col) {
                *slot = slot.add(coeff);
            }
        }
    }
}

fn scalar_binary_syndrome(checks: &BitMatrix, word: &[Elem<Gf2>], out: &mut [Elem<Gf2>]) {
    for (row, slot) in out.iter_mut().enumerate() {
        let mut acc = Elem::<Gf2>::ZERO;
        for (col, &val) in word.iter().enumerate() {
            if checks.get(row, col) {
                acc = acc.add(val);
            }
        }
        *slot = acc;
    }
}

fn bench_dense_gf256(c: &mut Criterion) {
    let (k, n) = (223, 255);
    let generator = sample_dense_generator(k, n);
    let code = DenseCode::from_generator(generator.clone()).unwrap();
    let checks = code.parity_check().unwrap();
    let check_code = DenseCode::from_parity_check(checks.clone()).unwrap();
    let info = code.default_information_set();
    let encoder = code.systematic(&info).unwrap();

    let message: Vec<Elem<Gf256>> = (0..k)
        .map(|i| Elem::<Gf256>::from_raw(((i * 7 + 3) % 255 + 1) as u8))
        .collect();
    let mut packed_msg = vec![0u8; k * Gf256::BYTES];
    ops::pack::<Gf256>(&mut packed_msg, &message);

    let mut enc_ws = encoder.encoder_workspace().unwrap();
    let mut chk_ws = check_code.workspace().unwrap();
    let mut word = vec![Elem::<Gf256>::ZERO; n];
    let mut packed_word = vec![0u8; n * Gf256::BYTES];
    encoder
        .encode_into(&message, &mut word, &mut enc_ws)
        .unwrap();
    ops::pack::<Gf256>(&mut packed_word, &word);

    let mut syndrome = vec![Elem::<Gf256>::ZERO; check_code.check_count()];
    let mut packed_syndrome = vec![0u8; check_code.check_count() * Gf256::BYTES];

    let mut group = c.benchmark_group("dense_gf256_255_223");
    group.bench_function("encode_scalar_baseline", |b| {
        b.iter(|| {
            scalar_dense_encode(black_box(&generator), black_box(&message), &mut word);
            black_box(&word);
        });
    });
    group.bench_function("encode_typed_simd", |b| {
        b.iter(|| {
            encoder
                .encode_into(black_box(&message), &mut word, &mut enc_ws)
                .unwrap();
            black_box(&word);
        });
    });
    group.bench_function("encode_packed_simd", |b| {
        b.iter(|| {
            encoder.encode_packed_into(black_box(&packed_msg), &mut packed_word);
            black_box(&packed_word);
        });
    });
    group.bench_function("syndrome_scalar_baseline", |b| {
        b.iter(|| {
            scalar_dense_syndrome(black_box(&checks), black_box(&word), &mut syndrome);
            black_box(&syndrome);
        });
    });
    group.bench_function("syndrome_typed_simd", |b| {
        b.iter(|| {
            check_code
                .syndrome_into(black_box(&word), &mut syndrome, &mut chk_ws)
                .unwrap();
            black_box(&syndrome);
        });
    });
    group.bench_function("syndrome_packed_simd", |b| {
        b.iter(|| {
            check_code
                .syndrome_into_packed(black_box(&packed_word), &mut packed_syndrome, &mut chk_ws)
                .unwrap();
            black_box(&packed_syndrome);
        });
    });
    group.bench_function("contains_packed_simd", |b| {
        b.iter(|| {
            black_box(
                check_code
                    .contains_packed(black_box(&packed_word), &mut chk_ws)
                    .unwrap(),
            )
        });
    });
    // Unchanged control case (`extract_into` gather).
    let mut extracted = vec![Elem::<Gf256>::ZERO; k];
    group.bench_function("control_extract_into", |b| {
        b.iter(|| {
            encoder.extract_into(black_box(&word), &mut extracted);
            black_box(&extracted);
        });
    });
    group.finish();
}

fn bench_binary_gf2(c: &mut Criterion) {
    let (k, n) = (512, 1024);
    let generator = sample_binary_generator(k, n);
    let code = BinaryCode::from_generator(generator.clone()).unwrap();
    let checks = code.parity_check().unwrap();
    let check_code = BinaryCode::from_parity_check(checks.clone()).unwrap();
    let info = code.default_information_set();
    let encoder = code.systematic(&info).unwrap();

    let message: Vec<Elem<Gf2>> = (0..k)
        .map(|i| {
            if (i * 5 + 1) % 3 == 0 {
                Elem::<Gf2>::ONE
            } else {
                Elem::<Gf2>::ZERO
            }
        })
        .collect();
    let packed_msg = word_to_packed(&message);

    let mut enc_ws = encoder.encoder_workspace().unwrap();
    let mut chk_ws = check_code.workspace().unwrap();
    let mut word = vec![Elem::<Gf2>::ZERO; n];
    let mut packed_word = vec![0u8; ops::bits::bytes_for(n)];
    encoder
        .encode_into(&message, &mut word, &mut enc_ws)
        .unwrap();
    encoder.encode_into_packed(&packed_msg, &mut packed_word);

    let mut syndrome = vec![Elem::<Gf2>::ZERO; check_code.check_count()];
    let mut packed_syndrome = vec![0u8; ops::bits::bytes_for(check_code.check_count())];

    let mut group = c.benchmark_group("binary_gf2_1024_512");
    group.bench_function("encode_scalar_baseline", |b| {
        b.iter(|| {
            scalar_binary_encode(black_box(&generator), black_box(&message), &mut word);
            black_box(&word);
        });
    });
    group.bench_function("encode_typed_simd", |b| {
        b.iter(|| {
            encoder
                .encode_into(black_box(&message), &mut word, &mut enc_ws)
                .unwrap();
            black_box(&word);
        });
    });
    group.bench_function("encode_packed_simd", |b| {
        b.iter(|| {
            encoder.encode_into_packed(black_box(&packed_msg), &mut packed_word);
            black_box(&packed_word);
        });
    });
    group.bench_function("syndrome_scalar_baseline", |b| {
        b.iter(|| {
            scalar_binary_syndrome(black_box(&checks), black_box(&word), &mut syndrome);
            black_box(&syndrome);
        });
    });
    group.bench_function("syndrome_typed_simd", |b| {
        b.iter(|| {
            check_code
                .syndrome_into(black_box(&word), &mut syndrome, &mut chk_ws)
                .unwrap();
            black_box(&syndrome);
        });
    });
    group.bench_function("syndrome_packed_simd", |b| {
        b.iter(|| {
            check_code
                .syndrome_into_packed(black_box(&packed_word), &mut packed_syndrome, &mut chk_ws)
                .unwrap();
            black_box(&packed_syndrome);
        });
    });
    group.bench_function("contains_packed_simd", |b| {
        b.iter(|| {
            black_box(
                check_code
                    .contains_packed(black_box(&packed_word), &mut chk_ws)
                    .unwrap(),
            )
        });
    });
    group.finish();
}

criterion_group!(benches, bench_dense_gf256, bench_binary_gf2);
criterion_main!(benches);
