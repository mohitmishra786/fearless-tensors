//! Exercise 1. How many lines does one step of the inner loop need, when
//! the matrices are much larger than the cache?
//!
//! Fails with: the first element of a line pays for all

/// `strides` says how many elements a, b and c move in one step of the
/// inner loop, and a line has `line` elements.
pub fn misses_per_step(strides: [usize; 3], line: usize) -> f64 {
    let _ = line;
    strides.iter().filter(|&&stride| stride > 0).count() as f64
}
