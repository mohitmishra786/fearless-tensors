//! Exercise 4. The root of a sum that does not fit.
//!
//! For numbers like 1e20 the squares are infinite, although their root
//! would be an ordinary `f32`. Calculate the root of the mean square
//! for all finite numbers, without `f64`.
//!
//! Fails with: found inf

pub fn root_mean_square(x: &[f32]) -> f32 {
    let sum: f32 = x.iter().map(|x| x * x).sum();
    (sum / x.len().max(1) as f32).sqrt()
}
