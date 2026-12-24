use colmat::{
    c32, c64,
    traits::math_utils::{absmax, mul_real},
};

use super::{BandScalar, component_abs_max};

#[test]
fn real_component_abs_max_matches_absmax_bits() {
    for x in [
        0.0_f32,
        -0.0_f32,
        1.0_f32,
        -1.0_f32,
        1e-30_f32,
        8e18_f32,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        f32::from_bits(1),
        -f32::from_bits(1),
        f32::MAX,
        -f32::MAX,
    ] {
        assert_eq!(component_abs_max(&x).to_bits(), absmax(&x).to_bits());
    }
    for x in [
        0.0_f64,
        -0.0_f64,
        1.0_f64,
        -1.0_f64,
        1e-30_f64,
        8e18_f64,
        f64::MIN_POSITIVE,
        -f64::MIN_POSITIVE,
        f64::from_bits(1),
        -f64::from_bits(1),
        f64::MAX,
        -f64::MAX,
    ] {
        assert_eq!(component_abs_max(&x).to_bits(), absmax(&x).to_bits());
    }
}

#[test]
fn complex_component_abs_max_avoids_l1_overflow() {
    let cases_c32 = [
        (c32::new(0.7 * f32::MAX, 0.5 * f32::MAX), 0.7 * f32::MAX),
        (c32::new(0.55 * f32::MAX, -0.6 * f32::MAX), 0.6 * f32::MAX),
        (
            c32::new(-0.75 * f32::MAX, -0.75 * f32::MAX),
            0.75 * f32::MAX,
        ),
    ];
    for (z, expected) in cases_c32 {
        assert!(absmax(&z).is_infinite(), "fixture must overflow |re|+|im|");
        assert_eq!(component_abs_max(&z), expected);
    }
    assert_eq!(component_abs_max(&c32::new(f32::MAX, 0.0)), f32::MAX);
    assert_eq!(component_abs_max(&c32::new(0.0, -f32::MAX)), f32::MAX);
    assert_eq!(component_abs_max(&c32::new(0.0, -1e-30)), 1e-30);

    let cases_c64 = [
        (c64::new(0.7 * f64::MAX, 0.5 * f64::MAX), 0.7 * f64::MAX),
        (c64::new(0.55 * f64::MAX, -0.6 * f64::MAX), 0.6 * f64::MAX),
        (
            c64::new(-0.75 * f64::MAX, -0.75 * f64::MAX),
            0.75 * f64::MAX,
        ),
    ];
    for (z, expected) in cases_c64 {
        assert!(absmax(&z).is_infinite(), "fixture must overflow |re|+|im|");
        assert_eq!(component_abs_max(&z), expected);
    }
    assert_eq!(component_abs_max(&c64::new(f64::MAX, 0.0)), f64::MAX);
    assert_eq!(component_abs_max(&c64::new(0.0, -f64::MAX)), f64::MAX);
    assert_eq!(component_abs_max(&c64::new(0.0, -1e-30)), 1e-30);
}

#[test]
fn complex_scaled_reflector_near_max_produces_finite_factor() {
    let col32 = [
        c32::new(0.1 * f32::MAX, -0.1 * f32::MAX),
        c32::new(0.55 * f32::MAX, 0.6 * f32::MAX),
    ];
    assert!(absmax(&col32[1]).is_infinite());
    let scale32 = component_abs_max(&col32[0]).max(component_abs_max(&col32[1]));
    let x0 = col32[0].divide_by_scale(scale32);
    let x1 = col32[1].divide_by_scale(scale32);
    let squares = x0.conjugated() * x0 + x1.conjugated() * x1;
    let (y, tau, alpha) = c32::reflector(x0, squares).expect("nonzero column reflector");
    let band = mul_real(&y, &scale32);
    let tail = x1 * alpha;
    assert!(band.re.is_finite() && band.im == 0.0);
    assert!(tau.re.is_finite() && tau.im.is_finite() && tau != c32::ZERO);
    assert!(tail.re.is_finite() && tail.im.is_finite());
    let expected_norm = 0.6825_f32.sqrt() * f32::MAX;
    assert!((band.re.abs() - expected_norm).abs() <= 10.0 * f32::EPSILON * expected_norm);

    let col64 = [
        c64::new(0.1 * f64::MAX, -0.1 * f64::MAX),
        c64::new(0.55 * f64::MAX, 0.6 * f64::MAX),
    ];
    assert!(absmax(&col64[1]).is_infinite());
    let scale64 = component_abs_max(&col64[0]).max(component_abs_max(&col64[1]));
    let x0 = col64[0].divide_by_scale(scale64);
    let x1 = col64[1].divide_by_scale(scale64);
    let squares = x0.conjugated() * x0 + x1.conjugated() * x1;
    let (y, tau, alpha) = c64::reflector(x0, squares).expect("nonzero column reflector");
    let band = mul_real(&y, &scale64);
    let tail = x1 * alpha;
    assert!(band.re.is_finite() && band.im == 0.0);
    assert!(tau.re.is_finite() && tau.im.is_finite() && tau != c64::ZERO);
    assert!(tail.re.is_finite() && tail.im.is_finite());
    let expected_norm = 0.6825_f64.sqrt() * f64::MAX;
    assert!((band.re.abs() - expected_norm).abs() <= 10.0 * f64::EPSILON * expected_norm);
}
