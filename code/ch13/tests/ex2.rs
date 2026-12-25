#[cfg_attr(feature = "starter", path = "../exercises/ex2_zero.rs")]
#[cfg_attr(not(feature = "starter"), path = "../solutions/ex2_zero.rs")]
mod answer;

use tensor::testing::Rng;

fn check(low: f32, high: f32) {
    let mut rng = Rng::new(3);
    let mut x: Vec<f32> = (0..500)
        .map(|_| low + (high - low) * (rng.unit() + 1.0) / 2.0)
        .collect();
    x.extend([low, high, 0.0]);
    let mut numbers = vec![0; x.len()];
    let (scale, zero) = answer::quantize(&x, &mut numbers);
    let half = (high.max(0.0) - low.min(0.0)) / 255.0 / 2.0;
    for (x, n) in x.iter().zip(&numbers) {
        let back = (i32::from(*n) - i32::from(zero)) as f32 * scale;
        let error = (x - back).abs();
        let most = if *x == 0.0 { 0.0 } else { 1.001 * half };
        assert!(error <= most, "the error is too large: {x} -> {back}");
    }
}

#[test]
fn only_positive_numbers() {
    check(0.0, 6.0);
}

#[test]
fn more_on_one_side() {
    check(-0.25, 3.0);
    check(-7.0, 1.0);
}
