//! Exercise 1. The largest element, in 8 lanes, when some are NaN.
//!
//! `f32::max` ignores a NaN if the other number is not one. This function
//! should do the same: the result is NaN only if all elements are, or if
//! there are none.
//!
//! Every comparison with a NaN is false. The starter then takes `x[i]`,
//! which is right when `best[i]` is the NaN, and wrong when `x[i]` is one:
//! the NaN replaces the best number so far. This is also what the
//! instruction `maxps` does, which returns its second operand if one of
//! them is NaN.
//!
//! The solution asks the other way round. If `x[i]` is NaN, `best[i]`
//! stays. So `best` must not start with NaN, but with a number that loses
//! against all others. A count of the numbers is not needed: if nothing is
//! larger than minus infinity, the slow way decides.

#![allow(clippy::needless_range_loop)]

pub fn largest(x: &[f32]) -> f32 {
    let (lanes, rest) = x.as_chunks::<8>();
    let mut best = [f32::NEG_INFINITY; 8];
    for x in lanes {
        for i in 0..8 {
            best[i] = if x[i] > best[i] { x[i] } else { best[i] };
        }
    }
    let found =
        best.iter().chain(rest).copied().fold(f32::NAN, f32::max);
    if found == f32::NEG_INFINITY || found.is_nan() {
        return x.iter().copied().fold(f32::NAN, f32::max);
    }
    found
}
