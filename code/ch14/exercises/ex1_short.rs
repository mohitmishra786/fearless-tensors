//! Exercise 1. A file that gets through a check.
//!
//! `accepts` compares the length of a file with its header, and it
//! calculates with `u32`, as an old program for 32-bit computers did.
//! In a release build an integer that is too large wraps around. Find
//! the two sizes for a file with 28 bytes, a header and nothing else,
//! that `accepts` lets through.
//!
//! Fails with: the check works

/// If the file has 4 bytes for each number of its first matrix
pub fn accepts(dim: u32, words: u32, length: usize) -> bool {
    let bytes = dim.wrapping_mul(words).wrapping_mul(4);
    bytes.wrapping_add(28) as usize == length
}

/// `dim` and `words`, both between 1 and 1,000,000
pub fn craft() -> (u32, u32) {
    (288, 32000)
}
