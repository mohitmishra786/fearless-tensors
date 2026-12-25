//! `exp`, `softmax` and the norms against calculations in `f64`.

use tensor::functions::{exp, silu};
use tensor::testing::Rng;
use tensor::{Cpu, TensorError};

/// The distance to the exact result, in steps between two `f32`.
fn ulps(found: f32, exact: f64) -> f64 {
    let size = (exact as f32).abs().max(f32::MIN_POSITIVE);
    let step = f64::from(size.next_up()) - f64::from(size);
    (f64::from(found) - exact).abs() / step
}

#[test]
fn exp_is_close() {
    let count = if cfg!(miri) { 500 } else { 1_000_000 };
    for n in 0..=count {
        let x = -110.0 + 198.7 * n as f32 / count as f32;
        let error = ulps(exp(x), f64::from(x).exp());
        assert!(error < 1.5, "{x}: {error}");
    }
}

#[test]
fn exp_of_special_numbers() {
    assert_eq!(exp(0.0), 1.0);
    assert_eq!(exp(-0.0), 1.0);
    assert_eq!(exp(88.73), f32::INFINITY);
    assert_eq!(exp(f32::INFINITY), f32::INFINITY);
    assert_eq!(exp(f32::NEG_INFINITY), 0.0);
    assert_eq!(exp(f32::MIN), 0.0);
    assert!(exp(88.72).is_finite());
    assert!(exp(f32::NAN).is_nan());
}

#[test]
fn slices_get_the_same_bits() {
    let mut rng = Rng::new(3);
    for cpu in [Cpu::plain(), Cpu::detect()] {
        for n in 0..40 {
            let x: Vec<f32> =
                (0..n).map(|_| 90.0 * rng.unit()).collect();
            let mut y = x.clone();
            cpu.exp(&mut y);
            assert!(x.iter().zip(&y).all(|(x, y)| exp(*x) == *y));
        }
    }
}

#[test]
fn softmax_of_all_lengths() {
    let mut rng = Rng::new(4);
    for cpu in [Cpu::plain(), Cpu::detect()] {
        for n in 1..100 {
            let offset = 1000.0 * rng.unit();
            let x: Vec<f32> =
                (0..n).map(|_| offset + 10.0 * rng.unit()).collect();
            let parts = x.iter().map(|y| f64::from(y - x[0]).exp());
            let parts: Vec<f64> = parts.collect();
            let sum: f64 = parts.iter().sum();
            let mut y = x;
            cpu.softmax(&mut y);
            for (y, part) in y.iter().zip(&parts) {
                let exact = part / sum;
                let error = (f64::from(*y) - exact).abs() / exact;
                assert!(error < 2e-6, "{n}: {error}");
            }
        }
    }
}

#[test]
fn softmax_of_special_numbers() {
    let softmax = |mut x: Vec<f32>| {
        Cpu::detect().softmax(&mut x);
        x
    };
    assert_eq!(softmax(vec![]), []);
    assert_eq!(softmax(vec![1e38]), [1.0]);
    assert_eq!(softmax(vec![f32::MIN; 4]), [0.25; 4]);
    assert_eq!(
        softmax(vec![5.0, f32::NEG_INFINITY, 5.0]),
        [0.5, 0.0, 0.5]
    );
    let nan = softmax(vec![1.0, f32::NAN]);
    assert!(nan.iter().all(|x| x.is_nan()));
    let all_masked = softmax(vec![f32::NEG_INFINITY; 2]);
    assert!(all_masked.iter().all(|x| x.is_nan()));
}

#[test]
fn norms() {
    let mut rng = Rng::new(5);
    for cpu in [Cpu::plain(), Cpu::detect()] {
        for n in [1, 7, 64, 100] {
            let mut random =
                || (0..n).map(|_| 9.0 * rng.unit()).collect::<Vec<_>>();
            let (x, w, b) = (random(), random(), random());
            let wide = |x: &[f32]| -> Vec<f64> {
                x.iter().map(|x| f64::from(*x)).collect()
            };
            let mean = |x: &[f64]| x.iter().sum::<f64>() / n as f64;
            let squares = |x: &[f64]| -> Vec<f64> {
                x.iter().map(|x| x * x).collect()
            };

            let exact = wide(&x);
            let scale = (mean(&squares(&exact)) + 1e-5).sqrt();
            let mut y = x.clone();
            cpu.rms_norm(&mut y, &w).unwrap();
            for i in 0..n {
                let exact = exact[i] / scale * f64::from(w[i]);
                assert!((f64::from(y[i]) - exact).abs() < 1e-4);
            }

            let center = mean(&exact);
            let exact: Vec<_> =
                exact.iter().map(|x| x - center).collect();
            let scale = (mean(&squares(&exact)) + 1e-5).sqrt();
            let mut y = x.clone();
            cpu.layer_norm(&mut y, &w, &b).unwrap();
            for i in 0..n {
                let exact = exact[i] / scale * f64::from(w[i])
                    + f64::from(b[i]);
                assert!((f64::from(y[i]) - exact).abs() < 1e-3);
            }
        }
    }
    let error = TensorError::Count { expected: 2, found: 3 };
    let cpu = Cpu::detect();
    assert_eq!(cpu.rms_norm(&mut [0.0; 2], &[0.0; 3]), Err(error));
    let mut zeros = [0.0; 3];
    cpu.rms_norm(&mut zeros, &[1.0; 3]).unwrap();
    assert_eq!(zeros, [0.0; 3]);
}

#[test]
fn silu_far_away() {
    assert_eq!(silu(0.0), 0.0);
    assert_eq!(silu(200.0), 200.0);
    assert_eq!(silu(-200.0), 0.0);
    assert!((silu(1.0) - 0.731_058_6).abs() < 1e-7);
}
