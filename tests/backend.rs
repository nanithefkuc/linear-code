//! Fail-closed backend tier verification for forced-tier and Intel SDE coverage
//! runs. When `LINEAR_CODE_REQUIRE_TIER` is set, asserts that `fgf` actually
//! resolved the requested tier for the host and for the byte-wide binary field
//! the matrix presentations exercise, rather than silently downgrading.

#[cfg(feature = "simd")]
#[test]
fn requested_tier_is_resolved_when_set() {
    use fgf::binary::{Polynomial, RS};
    use fgf::{Backend, FiniteField};

    type Gf256 = FiniteField<2, 8, Polynomial<RS>>;

    let Ok(requested) = std::env::var("LINEAR_CODE_REQUIRE_TIER") else {
        return;
    };
    let tier = Backend::from_name(&requested)
        .unwrap_or_else(|| panic!("unknown LINEAR_CODE_REQUIRE_TIER `{requested}`"));

    assert_eq!(
        fgf::backend(),
        tier,
        "fgf host resolves `{}` but `{requested}` was requested",
        fgf::backend().name()
    );
    assert_eq!(
        fgf::backend_for::<Gf256>(),
        tier,
        "Gf256 resolves `{}` but `{requested}` was requested",
        fgf::backend_for::<Gf256>().name()
    );
}
