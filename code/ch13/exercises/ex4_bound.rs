//! Exercise 4. How wrong can a dot product be?
//!
//! Each number of `x` is wrong by up to half a step, and so is each one
//! of `y`. Return the largest error that their dot product can have
//! because of that. The function below is almost right.
//!
//! Fails with: the error is larger than the bound

/// `x_scale` and `y_scale` are the steps of the 8-bit integers.
pub fn bound(x: &[f32], x_scale: f32, y: &[f32], y_scale: f32) -> f64 {
    let (dx, dy) = (f64::from(x_scale) / 2.0, f64::from(y_scale) / 2.0);
    let pairs = x.iter().zip(y);
    pairs
        .map(|(x, y)| (f64::from(x.abs()), f64::from(y.abs())))
        .map(|(x, y)| x * dy + y * dx)
        .sum()
}
