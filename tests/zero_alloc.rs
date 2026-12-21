//! Zero-allocation steady-state proof (`A4`) and packed-seam agreement tests
//! for `DenseCode`, `SystematicEncoder`, `BinaryCode`, and
//! `BinarySystematicEncoder`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use fgf::{
    Elem, FieldBuffer, FiniteField,
    binary::{Polynomial, RS},
    ops,
};
use gfm::bits::BitMatrix;
use gfm::dense::Matrix;
use linear_code::code::{Encoder, Gf1, IncrementalSyndrome, Membership, Syndrome};
use linear_code::matrix::{
    BinaryCode, DenseCode, packed_to_word_into, word_to_packed, word_to_packed_into,
};

struct CountingAlloc;

static ARMED: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static TEST_LOCK: Mutex<()> = Mutex::new(());

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if ARMED.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if ARMED.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn assert_zero_allocs(label: &str, f: impl FnOnce()) {
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    ARMED.store(true, Ordering::SeqCst);
    f();
    ARMED.store(false, Ordering::SeqCst);
    let count = ALLOC_COUNT.load(Ordering::SeqCst);
    assert_eq!(count, 0, "{label} performed {count} heap allocations");
}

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

#[test]
fn dense_steady_state_is_zero_alloc_and_packed_agrees() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (k, n) = (32, 64);
    let code = DenseCode::from_generator(sample_dense_generator(k, n)).unwrap();
    let check_code = DenseCode::from_parity_check(code.parity_check().unwrap()).unwrap();
    let info = code.default_information_set();
    let encoder = code.systematic(&info).unwrap();

    let message: Vec<Elem<Gf256>> = (0..k)
        .map(|i| Elem::<Gf256>::from_raw(((i * 7 + 3) % 255 + 1) as u8))
        .collect();
    let mut packed_msg = vec![0u8; k * Gf256::BYTES];
    ops::pack::<Gf256>(&mut packed_msg, &message);

    let mut enc_ws = encoder.encoder_workspace().unwrap();
    let mut gen_ws = code.workspace().unwrap();
    let mut chk_ws = check_code.workspace().unwrap();

    let mut word = vec![Elem::<Gf256>::ZERO; n];
    let mut packed_word = vec![0u8; n * Gf256::BYTES];
    let mut packed_word2 = vec![0u8; n * Gf256::BYTES];
    let mut syndrome = vec![Elem::<Gf256>::ZERO; code.check_count()];
    let mut packed_syndrome = vec![0u8; code.check_count() * Gf256::BYTES];

    assert_zero_allocs("Dense SystematicEncoder::encode_into", || {
        encoder
            .encode_into(&message, &mut word, &mut enc_ws)
            .unwrap();
    });
    assert_zero_allocs("Dense SystematicEncoder::encode_into_packed", || {
        encoder.encode_into_packed(&message, &mut packed_word);
    });
    assert_zero_allocs("Dense SystematicEncoder::encode_packed_into", || {
        encoder.encode_packed_into(&packed_msg, &mut packed_word2);
    });
    assert_eq!(packed_word, packed_word2);
    let mut unpacked = vec![Elem::<Gf256>::ZERO; n];
    ops::unpack::<Gf256>(&mut unpacked, &packed_word);
    assert_eq!(word, unpacked);

    assert_zero_allocs("DenseCode(Gen)::contains", || {
        assert!(code.contains(&word, &mut gen_ws).unwrap());
    });
    assert_zero_allocs("DenseCode(Gen)::contains_packed", || {
        assert!(code.contains_packed(&packed_word, &mut gen_ws).unwrap());
    });
    assert_zero_allocs("DenseCode(Gen)::syndrome_into", || {
        code.syndrome_into(&word, &mut syndrome, &mut gen_ws)
            .unwrap();
    });
    assert_zero_allocs("DenseCode(Gen)::syndrome_into_packed", || {
        code.syndrome_into_packed(&packed_word, &mut packed_syndrome, &mut gen_ws)
            .unwrap();
    });
    assert!(syndrome.iter().all(|e| e.is_zero()));
    assert!(ops::is_zero::<Gf256>(&packed_syndrome));

    // Corrupt one symbol and verify non-zero syndrome agreement across typed/packed.
    let mut corrupt = word.clone();
    corrupt[0] += Elem::<Gf256>::ONE;
    let mut corrupt_packed = packed_word.clone();
    ops::pack::<Gf256>(&mut corrupt_packed, &corrupt);

    assert_zero_allocs("DenseCode(Check)::contains", || {
        assert!(!check_code.contains(&corrupt, &mut chk_ws).unwrap());
    });
    assert_zero_allocs("DenseCode(Check)::contains_packed", || {
        assert!(
            !check_code
                .contains_packed(&corrupt_packed, &mut chk_ws)
                .unwrap()
        );
    });
    assert_zero_allocs("DenseCode(Check)::syndrome_into", || {
        check_code
            .syndrome_into(&corrupt, &mut syndrome, &mut chk_ws)
            .unwrap();
    });
    assert_zero_allocs("DenseCode(Check)::syndrome_into_packed", || {
        check_code
            .syndrome_into_packed(&corrupt_packed, &mut packed_syndrome, &mut chk_ws)
            .unwrap();
    });
    assert_zero_allocs("DenseCode(Gen)::update_syndrome_into", || {
        code.update_syndrome_into(0, Elem::<Gf256>::ONE, &mut syndrome, &mut gen_ws)
            .unwrap();
    });
    assert_zero_allocs("DenseCode(Check)::update_syndrome_into", || {
        check_code
            .update_syndrome_into(0, Elem::<Gf256>::ONE, &mut syndrome, &mut chk_ws)
            .unwrap();
    });
    let mut unpacked_syn = vec![Elem::<Gf256>::ZERO; check_code.check_count()];
    ops::unpack::<Gf256>(&mut unpacked_syn, &packed_syndrome);
    assert_eq!(syndrome, unpacked_syn);
    assert!(syndrome.iter().any(|e| !e.is_zero()));
}

#[test]
fn binary_steady_state_is_zero_alloc_and_packed_agrees() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (k, n) = (130, 260);
    let code = BinaryCode::from_generator(sample_binary_generator(k, n)).unwrap();
    let check_code = BinaryCode::from_parity_check(code.parity_check().unwrap()).unwrap();
    let info = code.default_information_set();
    let encoder = code.systematic(&info).unwrap();

    let message: Vec<Elem<Gf1>> = (0..k)
        .map(|i| {
            if (i * 5 + 1) % 3 == 0 {
                Elem::<Gf1>::ONE
            } else {
                Elem::<Gf1>::ZERO
            }
        })
        .collect();
    let packed_msg = word_to_packed(&message);

    let mut enc_ws = encoder.encoder_workspace().unwrap();
    let mut gen_ws = code.workspace().unwrap();
    let mut chk_ws = check_code.workspace().unwrap();

    let mut word = vec![Elem::<Gf1>::ZERO; n];
    let mut packed_word = vec![0u8; ops::bits::bytes_for(n)];
    let mut syndrome = vec![Elem::<Gf1>::ZERO; code.check_count()];
    let mut packed_syndrome = vec![0u8; ops::bits::bytes_for(code.check_count())];

    // Steady state: one unmeasured call first initializes any one-time lazy
    // state in the lower layers, which may allocate on first use in a fresh
    // process (nextest runs every test in its own process).
    encoder
        .encode_into(&message, &mut word, &mut enc_ws)
        .unwrap();
    assert_zero_allocs("BinarySystematicEncoder::encode_into", || {
        encoder
            .encode_into(&message, &mut word, &mut enc_ws)
            .unwrap();
    });
    assert_zero_allocs("BinarySystematicEncoder::encode_into_packed", || {
        encoder.encode_into_packed(&packed_msg, &mut packed_word);
    });
    let mut roundtrip = vec![Elem::<Gf1>::ZERO; n];
    assert_zero_allocs("packed_to_word_into", || {
        packed_to_word_into(&packed_word, &mut roundtrip);
    });
    assert_eq!(word, roundtrip);
    let mut repacked = vec![0u8; ops::bits::bytes_for(n)];
    assert_zero_allocs("word_to_packed_into", || {
        word_to_packed_into(&word, &mut repacked);
    });
    assert_eq!(packed_word, repacked);

    assert_zero_allocs("BinaryCode(Gen)::contains", || {
        assert!(code.contains(&word, &mut gen_ws).unwrap());
    });
    assert_zero_allocs("BinaryCode(Gen)::contains_packed", || {
        assert!(code.contains_packed(&packed_word, &mut gen_ws).unwrap());
    });
    assert_zero_allocs("BinaryCode(Gen)::syndrome_into", || {
        code.syndrome_into(&word, &mut syndrome, &mut gen_ws)
            .unwrap();
    });
    assert_zero_allocs("BinaryCode(Gen)::syndrome_into_packed", || {
        code.syndrome_into_packed(&packed_word, &mut packed_syndrome, &mut gen_ws)
            .unwrap();
    });
    assert!(syndrome.iter().all(|e| e.is_zero()));
    assert!(ops::bits::is_zero(&packed_syndrome, code.check_count()));

    let mut corrupt = word.clone();
    corrupt[0] += Elem::<Gf1>::ONE;
    let corrupt_packed = word_to_packed(&corrupt);

    assert_zero_allocs("BinaryCode(Check)::contains", || {
        assert!(!check_code.contains(&corrupt, &mut chk_ws).unwrap());
    });
    assert_zero_allocs("BinaryCode(Check)::contains_packed", || {
        assert!(
            !check_code
                .contains_packed(&corrupt_packed, &mut chk_ws)
                .unwrap()
        );
    });
    assert_zero_allocs("BinaryCode(Check)::syndrome_into", || {
        check_code
            .syndrome_into(&corrupt, &mut syndrome, &mut chk_ws)
            .unwrap();
    });
    assert_zero_allocs("BinaryCode(Check)::syndrome_into_packed", || {
        check_code
            .syndrome_into_packed(&corrupt_packed, &mut packed_syndrome, &mut chk_ws)
            .unwrap();
    });
    assert_zero_allocs("BinaryCode(Gen)::update_syndrome_into", || {
        code.update_syndrome_into(0, Elem::<Gf1>::ONE, &mut syndrome, &mut gen_ws)
            .unwrap();
    });
    assert_zero_allocs("BinaryCode(Check)::update_syndrome_into", || {
        check_code
            .update_syndrome_into(0, Elem::<Gf1>::ONE, &mut syndrome, &mut chk_ws)
            .unwrap();
    });
    let mut syn_from_packed = vec![Elem::<Gf1>::ZERO; check_code.check_count()];
    packed_to_word_into(&packed_syndrome, &mut syn_from_packed);
    assert_eq!(syndrome, syn_from_packed);
    assert!(syndrome.iter().any(|e| !e.is_zero()));
}
