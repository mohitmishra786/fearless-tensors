//! Exercise 1. How many lines does one step of the inner loop need, when
//! the matrices are much larger than the cache?
//!
//! A stride of 0 stays at one element, which is in the cache. A stride
//! of at least one line needs a new line in every step. In between, one
//! line serves several steps, so a step needs a part of a line.
//!
//! The common wrong answer counts every step that moves as a miss. Then
//! ipj costs as much as jpi, and the whole chapter has no subject.

/// `strides` says how many elements a, b and c move in one step of the
/// inner loop, and a line has `line` elements.
pub fn misses_per_step(strides: [usize; 3], line: usize) -> f64 {
    let of_one = |stride: usize| stride.min(line) as f64 / line as f64;
    strides.into_iter().map(of_one).sum()
}
