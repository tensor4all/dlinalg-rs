use colmat::{c32, c64};

use super::{
    MAX_TAG_WINDOW, TAG_MARGIN, TagCounter, TridiagScalar,
    kernels::{Reflector, Work, step},
};

/// Largest power of two not exceeding the maximum `|re|` or `|im|` of `v`, or
/// `1.0` for zero/non-finite inputs. Scaling by a power of two preserves
/// mantissa bits while avoiding overflow/underflow during verification.
fn power_of_two_scale(v: &[c64]) -> f64 {
    let max = v
        .iter()
        .fold(0.0_f64, |acc, x| acc.max(x.re.abs()).max(x.im.abs()));
    if !max.is_finite() || max == 0.0 {
        return 1.0;
    }
    let exp_bits = max.to_bits() & (0x7ff_u64 << 52);
    if exp_bits == 0 {
        max
    } else {
        f64::from_bits(exp_bits)
    }
}

fn verify_larfg<T: TridiagScalar + std::fmt::Debug>(
    orig: &[T],
    eps: f64,
    to_wide: fn(T) -> c64,
    expect_nonzero_tail: bool,
) {
    let mut x = orig.to_vec();
    let tau = T::larfg(&mut x);
    let tau_w = to_wide(tau);
    let beta_w = to_wide(x[0]);
    assert!(
        tau_w.re.is_finite() && tau_w.im.is_finite(),
        "non-finite tau {tau:?} for {orig:?}"
    );
    assert!(
        tau_w.re != 0.0 || tau_w.im != 0.0,
        "unexpected zero tau for {orig:?}"
    );
    assert!(
        beta_w.re.is_finite() && beta_w.im == 0.0,
        "bad beta {beta_w:?} for {orig:?}"
    );
    for &entry in &x[1..] {
        let w = to_wide(entry);
        assert!(
            w.re.is_finite() && w.im.is_finite(),
            "non-finite reflector tail {entry:?} for {orig:?}"
        );
    }
    if expect_nonzero_tail {
        assert!(
            x[1..].iter().any(|&entry| {
                let w = to_wide(entry);
                w.re != 0.0 || w.im != 0.0
            }),
            "reflector tail vanished for {orig:?}: {x:?}"
        );
    }

    let orig_w: Vec<c64> = orig.iter().copied().map(to_wide).collect();
    let scale = power_of_two_scale(&orig_w);
    let scaled_orig: Vec<c64> = orig_w
        .iter()
        .map(|z| c64::new(z.re / scale, z.im / scale))
        .collect();
    let scaled_beta = c64::new(beta_w.re / scale, beta_w.im / scale);

    let mut v = Vec::with_capacity(x.len());
    v.push(c64::new(1.0, 0.0));
    v.extend(x[1..].iter().copied().map(to_wide));

    // Unitarity of H = I - tau v v^H: tau + conj(tau) == |tau|^2 (v^H v).
    let v_norm_sq: f64 = v.iter().map(|z| z.re * z.re + z.im * z.im).sum();
    let tau_norm_sq = tau_w.re * tau_w.re + tau_w.im * tau_w.im;
    let unitarity = (2.0 * tau_w.re - tau_norm_sq * v_norm_sq).abs();
    let tol = 16.0 * eps;
    assert!(
        unitarity <= tol,
        "unitarity error {unitarity} > {tol} for {orig:?}"
    );

    // Annihilation: H^H x = (beta, 0, ...).
    let vhx = v
        .iter()
        .zip(&scaled_orig)
        .fold(c64::new(0.0, 0.0), |acc, (vk, xk)| acc + vk.conj() * *xk);
    let factor = tau_w.conj() * vhx;
    let x_norm = scaled_orig
        .iter()
        .map(|z| z.re * z.re + z.im * z.im)
        .sum::<f64>()
        .sqrt();
    for (k, (&xk, &vk)) in scaled_orig.iter().zip(&v).enumerate() {
        let out = xk - factor * vk;
        let expected = if k == 0 {
            scaled_beta
        } else {
            c64::new(0.0, 0.0)
        };
        let err = (out - expected).norm();
        assert!(
            err <= tol * x_norm,
            "entry {k} error {err} > {} for {orig:?}",
            tol * x_norm
        );
    }
}

#[test]
fn larfg_real_near_max_avoids_overflow() {
    let cases_f32: &[&[f32]] = &[
        &[0.75 * f32::MAX, 0.125 * f32::MAX],
        &[-0.75 * f32::MAX, 0.125 * f32::MAX],
        &[0.75 * f32::MAX, 0.5 * f32::MAX],
        &[0.6 * f32::MAX, -0.4 * f32::MAX, 0.4 * f32::MAX],
    ];
    for case in cases_f32 {
        verify_larfg(case, f32::EPSILON as f64, |z| c64::new(z as f64, 0.0), true);
    }

    let cases_f64: &[&[f64]] = &[
        &[0.75 * f64::MAX, 0.125 * f64::MAX],
        &[-0.75 * f64::MAX, 0.125 * f64::MAX],
        &[0.75 * f64::MAX, 0.5 * f64::MAX],
        &[0.6 * f64::MAX, -0.4 * f64::MAX, 0.4 * f64::MAX],
    ];
    for case in cases_f64 {
        verify_larfg(case, f64::EPSILON, |z| c64::new(z, 0.0), true);
    }
}

#[test]
fn larfg_complex_near_max_avoids_overflow() {
    let cases_c32: &[(&[c32], bool)] = &[
        (
            &[
                c32::new(0.75 * f32::MAX, 0.125 * f32::MAX),
                c32::new(0.125 * f32::MAX, -0.125 * f32::MAX),
            ],
            true,
        ),
        (
            &[
                c32::new(0.55 * f32::MAX, -0.55 * f32::MAX),
                c32::new(0.25 * f32::MAX, 0.25 * f32::MAX),
            ],
            true,
        ),
        (
            &[
                c32::new(-0.75 * f32::MAX, 0.25 * f32::MAX),
                c32::new(0.2 * f32::MAX, -0.15 * f32::MAX),
            ],
            true,
        ),
        (&[c32::new(0.75 * f32::MAX, 0.5 * f32::MAX)], false),
    ];
    for &(case, has_tail) in cases_c32 {
        verify_larfg(
            case,
            f32::EPSILON as f64,
            |z| c64::new(z.re as f64, z.im as f64),
            has_tail,
        );
    }

    let cases_c64: &[(&[c64], bool)] = &[
        (
            &[
                c64::new(0.75 * f64::MAX, 0.125 * f64::MAX),
                c64::new(0.125 * f64::MAX, -0.125 * f64::MAX),
            ],
            true,
        ),
        (
            &[
                c64::new(0.55 * f64::MAX, -0.55 * f64::MAX),
                c64::new(0.25 * f64::MAX, 0.25 * f64::MAX),
            ],
            true,
        ),
        (
            &[
                c64::new(-0.75 * f64::MAX, 0.25 * f64::MAX),
                c64::new(0.2 * f64::MAX, -0.15 * f64::MAX),
            ],
            true,
        ),
        (&[c64::new(0.75 * f64::MAX, 0.5 * f64::MAX)], false),
    ];
    for &(case, has_tail) in cases_c64 {
        verify_larfg(case, f64::EPSILON, |z| z, has_tail);
    }
}

#[test]
fn larfg_near_min_positive_and_subnormal() {
    verify_larfg(
        &[f32::MIN_POSITIVE, 0.5 * f32::MIN_POSITIVE],
        f32::EPSILON as f64,
        |z| c64::new(z as f64, 0.0),
        true,
    );
    verify_larfg(
        &[f64::MIN_POSITIVE, 0.5 * f64::MIN_POSITIVE],
        f64::EPSILON,
        |z| c64::new(z, 0.0),
        true,
    );
    verify_larfg(
        &[
            c32::new(f32::MIN_POSITIVE, -0.5 * f32::MIN_POSITIVE),
            c32::new(0.25 * f32::MIN_POSITIVE, 0.5 * f32::MIN_POSITIVE),
        ],
        f32::EPSILON as f64,
        |z| c64::new(z.re as f64, z.im as f64),
        true,
    );
    verify_larfg(
        &[
            c64::new(f64::MIN_POSITIVE, -0.5 * f64::MIN_POSITIVE),
            c64::new(0.25 * f64::MIN_POSITIVE, 0.5 * f64::MIN_POSITIVE),
        ],
        f64::EPSILON,
        |z| z,
        true,
    );

    // Subnormal inputs: tau and reflector tail match the unscaled unit problem
    // bit-for-bit, and beta stays finite.
    let mut sub_f32 = [f32::from_bits(1), f32::from_bits(1)];
    let mut unit_f32 = [1.0_f32, 1.0_f32];
    let tau_sub = f32::larfg(&mut sub_f32);
    let tau_unit = f32::larfg(&mut unit_f32);
    assert_eq!(tau_sub.to_bits(), tau_unit.to_bits());
    assert_eq!(sub_f32[1].to_bits(), unit_f32[1].to_bits());
    assert!(sub_f32[0].is_finite() && sub_f32[0].is_sign_negative());

    let mut sub_c64 = [
        c64::new(f64::from_bits(1), -f64::from_bits(1)),
        c64::new(f64::from_bits(1), 0.0),
    ];
    let mut unit_c64 = [c64::new(1.0, -1.0), c64::new(1.0, 0.0)];
    let tau_sub = c64::larfg(&mut sub_c64);
    let tau_unit = c64::larfg(&mut unit_c64);
    assert_eq!(tau_sub.re.to_bits(), tau_unit.re.to_bits());
    assert_eq!(tau_sub.im.to_bits(), tau_unit.im.to_bits());
    assert_eq!(sub_c64[1].re.to_bits(), unit_c64[1].re.to_bits());
    assert_eq!(sub_c64[1].im.to_bits(), unit_c64[1].im.to_bits());
    assert!(sub_c64[0].re.is_finite() && sub_c64[0].im == 0.0);
}

#[test]
fn larfg_zero_tail_and_real_head_is_noop() {
    let mut x = [f64::MAX, 0.0];
    assert_eq!(f64::larfg(&mut x), 0.0);
    assert_eq!(x, [f64::MAX, 0.0]);

    let mut z = [c64::new(f64::MAX, 0.0), c64::new(0.0, 0.0)];
    assert_eq!(c64::larfg(&mut z), c64::new(0.0, 0.0));
    assert_eq!(z, [c64::new(f64::MAX, 0.0), c64::new(0.0, 0.0)]);
}

#[test]
fn tag_counter_stays_within_margin_and_wraps() {
    assert!(TagCounter::new(TAG_MARGIN - 1).is_err());
    assert!(TagCounter::new(0).is_err());
    assert!(TagCounter::new(-1).is_err());

    // Exact minimum valid MPI_TAG_UB = TAG_MARGIN yields only tag 0.
    let mut tiny = TagCounter::new(TAG_MARGIN).unwrap();
    for _ in 0..10 {
        assert_eq!(tiny.next(), 0);
    }

    // Small tag_ub below MAX_TAG_WINDOW wraps at tag_ub - TAG_MARGIN + 1.
    let small_ub = TAG_MARGIN + 9;
    let mut small = TagCounter::new(small_ub).unwrap();
    for i in 0..50 {
        let tag = small.next();
        assert!((0..=small_ub - TAG_MARGIN).contains(&tag));
        assert_eq!(tag, i % 10);
    }

    // Standard MPI minimum (32767) and i32::MAX wrap modulo MAX_TAG_WINDOW
    // and never exceed tag_ub - TAG_MARGIN.
    for ub in [32_767, i32::MAX] {
        let mut counter = TagCounter::new(ub).unwrap();
        let limit = ub - TAG_MARGIN;
        for i in 0..(MAX_TAG_WINDOW * 3 + 17) {
            let tag = counter.next();
            assert!((0..=limit).contains(&tag));
            assert_eq!(tag, i % MAX_TAG_WINDOW);
        }
    }
}

#[test]
fn step_near_max_trailing_block_avoids_overflow() {
    // Real 3x3 band-2: first-column tail [0.25, 0.125], trailing 2x2 = 0.75 * MAX * I.
    // f32 (both contiguous and split across head/tail)
    for n1 in [2usize, 1] {
        let band = 2usize;
        let width = 2 * band;
        let big = 0.75_f32 * f32::MAX;
        let mut col0 = [0.0_f32, 0.25, 0.125, 0.0];
        let mut reflector = Reflector::<f32>::new(band);
        reflector.start(&mut col0, 2);
        let mut work = Work::<f32>::new(band);
        let (mut head, mut tail) = if n1 == 2 {
            (vec![big, 0.0, 0.0, 0.0, big, 0.0, 0.0, 0.0], vec![])
        } else {
            (vec![big, 0.0, 0.0, 0.0], vec![big, 0.0, 0.0, 0.0])
        };
        step(
            &mut head,
            &mut tail,
            n1,
            band,
            2,
            0,
            &mut reflector,
            &mut work,
        );
        let (d1, e1, d2) = if n1 == 2 {
            (head[0], head[1], head[width])
        } else {
            (head[0], head[1], tail[0])
        };
        assert!(d1.is_finite() && e1.is_finite() && d2.is_finite());
        let tol = 16.0 * f32::EPSILON * big;
        assert!((d1 - big).abs() <= tol, "d1={d1} big={big}");
        assert!((d2 - big).abs() <= tol, "d2={d2} big={big}");
        assert!(e1.abs() <= tol, "e1={e1}");
    }

    // f64 (both contiguous and split across head/tail)
    for n1 in [2usize, 1] {
        let band = 2usize;
        let width = 2 * band;
        let big = 0.75_f64 * f64::MAX;
        let mut col0 = [0.0_f64, 0.25, 0.125, 0.0];
        let mut reflector = Reflector::<f64>::new(band);
        reflector.start(&mut col0, 2);
        let mut work = Work::<f64>::new(band);
        let (mut head, mut tail) = if n1 == 2 {
            (vec![big, 0.0, 0.0, 0.0, big, 0.0, 0.0, 0.0], vec![])
        } else {
            (vec![big, 0.0, 0.0, 0.0], vec![big, 0.0, 0.0, 0.0])
        };
        step(
            &mut head,
            &mut tail,
            n1,
            band,
            2,
            0,
            &mut reflector,
            &mut work,
        );
        let (d1, e1, d2) = if n1 == 2 {
            (head[0], head[1], head[width])
        } else {
            (head[0], head[1], tail[0])
        };
        assert!(d1.is_finite() && e1.is_finite() && d2.is_finite());
        let tol = 16.0 * f64::EPSILON * big;
        assert!((d1 - big).abs() <= tol, "d1={d1} big={big}");
        assert!((d2 - big).abs() <= tol, "d2={d2} big={big}");
        assert!(e1.abs() <= tol, "e1={e1}");
    }

    // Complex c64 with trailing 0.75 * MAX * I
    {
        let band = 2usize;
        let width = 2 * band;
        let big = 0.75_f64 * f64::MAX;
        let mut col0 = [
            c64::new(0.0, 0.0),
            c64::new(0.25, -0.125),
            c64::new(0.125, 0.0625),
            c64::new(0.0, 0.0),
        ];
        let mut reflector = Reflector::<c64>::new(band);
        reflector.start(&mut col0, 2);
        let mut work = Work::<c64>::new(band);
        let mut head = vec![
            c64::new(big, 0.0),
            c64::new(0.0, 0.0),
            c64::new(0.0, 0.0),
            c64::new(0.0, 0.0),
            c64::new(big, 0.0),
            c64::new(0.0, 0.0),
            c64::new(0.0, 0.0),
            c64::new(0.0, 0.0),
        ];
        let mut tail = vec![];
        step(
            &mut head,
            &mut tail,
            2,
            band,
            2,
            0,
            &mut reflector,
            &mut work,
        );
        let (d1, e1, d2) = (head[0], head[1], head[width]);
        assert!(d1.re.is_finite() && d1.im == 0.0);
        assert!(d2.re.is_finite() && d2.im == 0.0);
        assert!(e1.re.is_finite() && e1.im.is_finite());
        let tol = 16.0 * f64::EPSILON * big;
        assert!((d1.re - big).abs() <= tol, "d1={d1:?} big={big}");
        assert!((d2.re - big).abs() <= tol, "d2={d2:?} big={big}");
        assert!(e1.re.abs() <= tol && e1.im.abs() <= tol, "e1={e1:?}");
    }
}
