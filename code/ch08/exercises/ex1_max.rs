//! Exercise 1. The largest element, in 8 lanes, when some are NaN.
//!
//! `f32::max` ignores a NaN if the other number is not one. This function
//! should do the same: the result is NaN only if all elements are, or if
//! there are none.
//!
//! Fails with: a NaN must not hide a number

#![allow(clippy::needless_range_loop)]

pub fn largest(x: &[f32]) -> f32 {
    let (x, rest) = x.as_chunks::<8>();
    let mut best = [f32::NAN; 8];
    for x in x {
        for i in 0..8 {
            best[i] = if best[i] > x[i] { best[i] } else { x[i] };
        }
    }
    best.iter().chain(rest).copied().fold(f32::NAN, f32::max)
}
