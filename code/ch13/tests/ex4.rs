#[cfg_attr(feature = "starter", path = "../exercises/ex4_bound.rs")]
#[cfg_attr(
    not(feature = "starter"),
    path = "../solutions/ex4_bound.rs"
)]
mod answer;

use tensor::testing::Rng;
use tensor::{Bytes, Cpu, QuantRow};

/// The bound, and the error that there is
fn both(x: &[f32], y: &[f32]) -> (f64, f64) {
    let (cpu, n) = (Cpu::detect(), x.len());
    let (mut xs, mut ys) = (vec![0; n], vec![0; n]);
    let x_scale = cpu.quantize(x, &mut xs).unwrap();
    let y_scale = cpu.quantize(y, &mut ys).unwrap();
    let found = Bytes::detect()
        .dot(
            QuantRow::new(&xs, x_scale).unwrap(),
            QuantRow::new(&ys, y_scale).unwrap(),
        )
        .unwrap();
    let pairs = x.iter().zip(y);
    let exact: f64 =
        pairs.map(|(x, y)| f64::from(*x) * f64::from(*y)).sum();
    let error = (f64::from(found) - exact).abs();
    (answer::bound(x, x_scale, y, y_scale), error)
}

#[test]
fn holds_for_the_worst_numbers() {
    // The scales are 1, and 1.5 becomes 2.
    let (mut x, mut y) = (vec![1.5; 1000], vec![1.5; 1000]);
    (x[0], y[0]) = (127.0, 0.0);
    (x[1], y[1]) = (0.0, 127.0);
    let (bound, error) = both(&x, &y);
    assert!(
        error <= bound,
        "the error is larger than the bound: {error} > {bound}"
    );
    assert!(bound < 2.0 * error, "{bound} is far above {error}");
}

#[test]
fn holds_for_random_numbers() {
    let mut rng = Rng::new(9);
    for n in [1, 10, 100, 1000] {
        let x: Vec<f32> = (0..n).map(|_| rng.unit()).collect();
        let y: Vec<f32> = (0..n).map(|_| rng.unit()).collect();
        let (bound, error) = both(&x, &y);
        // A little more for the roundings of f32
        assert!(error <= bound + 1e-6 * n as f64, "{error} > {bound}");
    }
}
