//! Exercise 4, solved. If x is wrong by dx and y by dy, the product is
//!
//! ```text
//! (x + dx) * (y + dy) = x * y + x * dy + y * dx + dx * dy
//! ```
//!
//! The last term is small if both numbers are many steps large. For
//! numbers of one or two steps it matters.

/// `x_scale` and `y_scale` are the steps of the 8-bit integers.
pub fn bound(x: &[f32], x_scale: f32, y: &[f32], y_scale: f32) -> f64 {
    let (dx, dy) = (f64::from(x_scale) / 2.0, f64::from(y_scale) / 2.0);
    let pairs = x.iter().zip(y);
    pairs
        .map(|(x, y)| (f64::from(x.abs()), f64::from(y.abs())))
        .map(|(x, y)| x * dy + y * dx + dx * dy)
        .sum()
}
