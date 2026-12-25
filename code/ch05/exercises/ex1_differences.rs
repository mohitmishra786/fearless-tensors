//! Exercise 1. The differences between neighbours, without a single
//! path to a panic and without `unsafe`.
//!
//! Fails with: a path to a panic

/// y[i] = x[i + 1] - x[i], as often as both slices allow.
#[inline(never)]
pub fn differences(x: &[f32], y: &mut [f32]) {
    let count = y.len().min(x.len().saturating_sub(1));
    for i in 0..count {
        let position = count - 1 - i;
        y[position] = x[position + 1] - x[position];
    }
}
